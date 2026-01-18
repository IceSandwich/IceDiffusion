#include <icediffusion/icediffusion.h>
#include <ggml.h>
#include <ggml-cuda.h>
#include <ggml-cpu.h>
#include <iostream>
#include <spdlog/spdlog.h>
#include <ggml-impl.h>
#include "textmodel/clipmodel.hpp"
#include "nn/context.hpp"
#include <icediffusion/filesystem/safetensors.h>
#include <icediffusion/tokenizer/clip_tokenizer.h>
#include <algorithm>
#include <numeric>
#include "utils/tensors.hpp"

struct GraphCtx {
	ggml_context* ctx = nullptr;
	std::vector<uint8_t> buf;

	GraphCtx() {
		std::size_t buf_size = ggml_tensor_overhead() * GGML_DEFAULT_GRAPH_SIZE + ggml_graph_overhead();
		buf.resize(buf_size);

		ggml_init_params params{
			buf_size,
			buf.data(),
			true
		};

		ctx = ggml_init(params);
	}

	ggml_cgraph* BuildGraph(ggml_tensor* result) {
		ggml_cgraph* gf = ggml_new_graph(ctx);
		ggml_build_forward_expand(gf, result);
		return gf;
	}

	void Free() {
		if (ctx) {
			ggml_free(ctx);
			ctx = nullptr;
		}
	}

	~GraphCtx() {
		Free();
	}
};

struct Backend {
	ggml_backend_t backend = nullptr;
	ggml_backend_buffer_type_t buft;
	size_t alignment;

	Backend() {
		backend = ggml_backend_cuda_init(0);
		if (!backend) {
			spdlog::error("init cuda backend fail. use cpu instead.");
			backend = ggml_backend_cpu_init();
		}
		buft = ggml_backend_get_default_buffer_type(backend);
		alignment = ggml_backend_buft_get_alignment(buft);
	}

	ggml_backend_buffer_t AllocBuffer(std::size_t buffer) {
		return ggml_backend_alloc_buffer(backend, buffer);
	}

	std::size_t GetAllocSize(ggml_tensor* tensor) {
		return GGML_PAD(ggml_backend_buft_get_alloc_size(buft, tensor), alignment);
	}

	std::size_t PadAlign(std::size_t n) {
		return GGML_PAD(n, alignment);
	}

	~Backend() {
		if (backend) {
			ggml_backend_free(backend);
			backend = nullptr;
		}
	}
};

struct Model {
	ggml_tensor* Forward(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b) {
		return ggml_mul_mat(ctx, a, b);
	}
};

const int rows_A = 4, cols_A = 2;

float matrix_A[rows_A * cols_A] = {
	2, 8,
	5, 1,
	4, 2,
	8, 6
};

const int rows_B = 3, cols_B = 2;
/* Transpose([
	10, 9, 5,
	5, 9, 4
]) 2 rows, 3 cols */
float matrix_B[rows_B * cols_B] = {
	10, 5,
	9, 9,
	5, 4
};

void coremain2() {
	Backend backend;

	ggml_backend_buffer_t buffer = ggml_backend_alloc_buffer(backend.backend, static_cast<std::size_t>(3) * 1024 * 1024 * 1024); // 3GiB
	
	GraphCtx g_ctx;
	Model model;
	
	ggml_tensor* tensor_a = ggml_new_tensor_2d(g_ctx.ctx, GGML_TYPE_F32, cols_A, rows_A);
	//GGML_MAX_NAME
	//ggml_set_name(tensor_a, "a");
	ggml_tensor* tensor_b = ggml_new_tensor_2d(g_ctx.ctx, GGML_TYPE_F32, cols_B, rows_B);
	ggml_tensor* tensor_c = model.Forward(g_ctx.ctx, tensor_a, tensor_b);
	ggml_cgraph* graph = g_ctx.BuildGraph(tensor_c);
	//g_ctx.Free();

	//ggml_backend_alloc_ctx_tensors(g_ctx.ctx, )

	//ggml_get_first_tensor(g_ctx.ctx);

	//ggml_backend_sched_graph_compute(backend.sched, graph);
	//ggml_tensor* retsult = ggml_graph_node(graph, -1);

	//char* buffer_base = static_cast<char*>(ggml_backend_buffer_get_base(buffer));
	//ggml_backend_tensor_alloc(buffer, tensor_a, buffer_base + 0);

	// 其实不是分配内存的结构，而是安排一个buffer中如何摆放tensor的存储
	// 默认是线性的，即： tensor1 + padding + tensor2 + padding + ...
	ggml_tallocr alloc = ggml_tallocr_new(buffer);
	
	for (ggml_tensor* t = ggml_get_first_tensor(g_ctx.ctx); t != nullptr; t = ggml_get_next_tensor(g_ctx.ctx, t)) {
		// 内部获取tensor的大小，安排在buffer中的offset然后设置tensor的buffer为我们提供的buffer空间，并且init空间
		ggml_status status = ggml_tallocr_alloc(&alloc, t);
		if (status != GGML_STATUS_SUCCESS) {
			spdlog::error("failed to alloc tensor: {}", ggml_get_name(t));
		}
	}

	ggml_backend_tensor_set(tensor_a, matrix_A, 0, ggml_nbytes(tensor_a));
	ggml_backend_tensor_set(tensor_b, matrix_B, 0, ggml_nbytes(tensor_b));

	ggml_status status = ggml_backend_graph_compute(backend.backend, graph);
	if (status != GGML_STATUS_SUCCESS) {
		spdlog::error("failed to compute graph.");
	}

	ggml_tensor* result = ggml_graph_node(graph, -1);
	if (result == tensor_c) {
		spdlog::error("same tensor actually");
	}

	// create a array to print result
	std::vector<float> out_data(ggml_nelements(result));

	// bring the data from the backend memory
	ggml_backend_tensor_get(result, out_data.data(), 0, ggml_nbytes(result));

	// expected result:
	// [ 60.00 55.00 50.00 110.00
	//  90.00 54.00 54.00 126.00
	//  42.00 29.00 28.00 64.00 ]

	printf("mul mat (%d x %d) (transposed result):\n[", (int)result->ne[0], (int)result->ne[1]);
	for (int j = 0; j < result->ne[1] /* rows */; j++) {
		if (j > 0) {
			printf("\n");
		}

		for (int i = 0; i < result->ne[0] /* cols */; i++) {
			printf(" %.2f", out_data[j * result->ne[0] + i]);
		}
	}
	printf(" ]\n");


	if (buffer) {
		ggml_backend_buffer_free(buffer);
	}

	printf("\n");
}

float halfToFullFloat(uint16_t h) {
	// 提取符号、指数、尾数
	uint16_t sign = (h >> 15) & 0x1;
	uint16_t exponent = (h >> 10) & 0x1F;
	uint16_t fraction = h & 0x3FF;

	// 处理特殊情况（0，INF，NaN）
	if (exponent == 0) {
		if (fraction == 0) {
			return sign ? -0.0f : 0.0f; // 处理零
		}
		else {
			// 非规格化数值
			return (sign ? -1 : 1) * fraction * pow(2, -24); // 非规格化数
		}
	}
	else if (exponent == 31) {
		if (fraction == 0) {
			return sign ? -INFINITY : INFINITY; // 处理无穷大
		}
		else {
			return NAN; // 处理NaN
		}
	}

	// 计算规格化数值
	float f = (1 + fraction / 1024.0f) * pow(2, exponent - 15);
	return sign ? -f : f;
}

void coremain() {
	IceDiffusion::NN::Context context(GGML_TYPE_F32);

	IceDiffusion::Tokenizer::PromptParserResult parseResult = IceDiffusion::Tokenizer::PromptParser::Parse("A cute little cat walking in the street.");
	IceDiffusion::Tokenizer::CLIPTokenizerForSD tokenizer("F:\\Projects\\IceSandwich\\IceDiffusion\\assets\\sd1_tokenizer");
	IceDiffusion::FileSystem::SafeTensorsReader safetensors;
	//std::string modelFilename = "D:\\Projects\\Github\\stable-diffusion-webui-forge\\models\\Stable-diffusion\\DragonfruitDogLoraMerge06_v1.safetensors";
	std::string modelFilename = "D:\\Projects\\Github\\stable-diffusion-webui-forge\\models\\Stable-diffusion\\bananaSplitzXL_vee8PointOh.safetensors";
	if (!safetensors.Open(modelFilename)) {
		throw std::exception("failed to open tensor");
	}

	IceDiffusion::TextModel::SD1xTextModel textModel(&context);
	context.StoreContextState();

	std::vector<std::pair<std::string, ggml_tensor*>> weight_tensors;
	std::string prefix = "cond_stage_model.";
	textModel.NamedParameters(weight_tensors, prefix);
	//std::size_t weight_params_size = context.GetAllocSize(weight_tensors);
	//context.AllocWeightBuffer(weight_params_size);
	//for (const auto& [_, t]: weight_tensors) {
	//	ggml_set_name(t, prefix.c_str() + prefix.length());
	//}

	auto encodedPrompt = tokenizer.Encode(parseResult.prompts);
	auto separateEncoded = IceDiffusion::Utils::SeparateWordIdWeightedPair(encodedPrompt);

	//context.RestoreContextState();
	std::size_t len = std::get<0>(separateEncoded).size();
	ggml_tensor* input_ids = context.CreateI32Tensor1d(len);
	ggml_tensor* input_weights = context.CreateTensor1d(len);
	ggml_tensor* result = textModel.Forward(input_ids);
	//std::vector<ggml_tensor*> middle_tensors = context.GetTensorsAfterContextState();
	//std::vector<ggml_tensor*> middle_tensors2;

	//for (const auto&[k, v] : weight_tensors) {
	//	ggml_set_name(v, "param");
	//}
	//context.ForeachTensors([&middle_tensors2](ggml_tensor* t) {
	//	if (!std::strcmp(t->name, "param")) {
	//		return;
	//	}
	//	middle_tensors2.push_back(t);
	//});

	//std::size_t middle_params_size = context.GetAllocSize(middle_tensors2);
	//context.AllocOrReallocMiddleBuffer(middle_params_size);

	ggml_cgraph* graph = context.BuildGraph(result);
	//context.AssignWeightTensors(weight_tensors);
	//context.AssignMiddleTensors(middle_tensors2);
	
	ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(context.GetRawBackend()));
	ggml_gallocr_alloc_graph(allocr, graph);

	context.InitConstTensorsInBackend();

	auto cost = context.Compute(graph);
	spdlog::info("Time taken: {} ms", cost.count());
	
	ggml_gallocr_free(allocr);
	printf("\n");
#if 0
	IceDiffusion::FileSystem::TensorInfo tensorInfo;
	std::vector<uint16_t> tensorData;
	//std::string key = "cond_stage_model.transformer.text_model.embeddings.position_embedding.weight";
	//if (safetensors.GetTensorInfo(key, &tensorInfo)) {
	//	auto view = safetensors.ViewTensor(tensorInfo);
	//	auto count = std::accumulate(tensorInfo.shape.begin(), tensorInfo.shape.end(), 1, std::multiplies<int64_t>());
	//	uint16_t* data = reinterpret_cast<uint16_t*>(view->GetRawPointer());
	//	std::vector<float> weight;
	//	weight.resize(count);
	//	for (int i = 0; i < count; ++i) {
	//		weight[i] = halfToFullFloat(data[i]);
	//	}
	//	printf("\n");
	//}

	std::size_t total_param_request = 0;
	const char* paramName = "icediffusion.params";
	for (auto& item : tensors) {
		std::cout << item.first << "\t[" << item.second->ne[0] << ", " << item.second->ne[1] << ", " << item.second->ne[2] << ", " << item.second->ne[3] << "]" << std::endl;

		ggml_set_name(item.second, paramName);
		if (!safetensors.GetTensorInfo(item.first, &tensorInfo)) {
			spdlog::error("[Error]Cannot get tensor param from safetensor: {}", item.first);
			continue;
		}

		std::size_t this_size = backend.GetAllocSize(item.second);
		total_param_request += this_size;
	}

	std::vector<ggml_tensor*> middle_tensors;
	std::size_t middle_tensors_size = 0;
	for (ggml_tensor* t = ggml_get_first_tensor(context.ctx); t != nullptr; t = ggml_get_next_tensor(context.ctx, t)) {
		if (!strcmp(ggml_get_name(t), paramName)) continue;

		middle_tensors.push_back(t);
		std::size_t this_size = backend.GetAllocSize(t);
		middle_tensors_size += this_size;
	}
	

	std::cout << "ParamBuffer need " << total_param_request / 1024 / 1024 << "MB, ";
	total_param_request = backend.PadAlign(total_param_request);
	std::cout << "request to alloc " << total_param_request / 1024 / 1024 << "MB" << std::endl;
	ggml_backend_buffer_t paramBuffer = backend.AllocBuffer(total_param_request);
	ggml_tallocr paramAlloc = ggml_tallocr_new(paramBuffer);
	for (auto& item : tensors) {
		auto count = std::accumulate(tensorInfo.shape.begin(), tensorInfo.shape.end(), 1, std::multiplies<int64_t>());
		tensorData.resize(count);

		auto view = safetensors.ViewTensor(tensorInfo);
		uint16_t* data = reinterpret_cast<uint16_t*>(view->GetRawPointer());
		std::copy(data, data + count, tensorData.data());

		ggml_status status = ggml_tallocr_alloc(&paramAlloc, item.second);
		if (status != GGML_STATUS_SUCCESS) {
			spdlog::error("failed to alloc tensor: {}", item.first);
			continue;
		}
		ggml_backend_tensor_set(item.second, tensorData.data(), 0, count * 2 * sizeof(char));
	}

	std::cout << "MiddleBuffer need " << middle_tensors_size / 1024 / 1024 << "MB, ";
	middle_tensors_size = backend.PadAlign(middle_tensors_size);
	std::cout << "request to alloc " << middle_tensors_size / 1024 / 1024 << "MB" << std::endl;
	ggml_backend_buffer_t middleBuffer = backend.AllocBuffer(middle_tensors_size);
	ggml_tallocr middleAlloc = ggml_tallocr_new(middleBuffer);
	for (ggml_tensor* t : middle_tensors) {
		std::size_t this_size = backend.GetAllocSize(t);
		if (this_size == 0) continue;

		// 内部获取tensor的大小，安排在buffer中的offset然后设置tensor的buffer为我们提供的buffer空间，并且init空间
		ggml_status status = ggml_tallocr_alloc(&middleAlloc, t);
		if (status != GGML_STATUS_SUCCESS) {
			spdlog::error("failed to alloc tensor: {}", ggml_get_name(t));
		}
	}

	for (auto initfunc : context.init) {
		initfunc();
	}

	ggml_tensor* condOut = textModelGraph.Compute(std::get<0>(separateEncoded));

	std::vector<float> out = IceDiffusion::Utils::CopyTensorFromBackend(&context, condOut);

	printf("\n");
#endif

}

#if 0
ggml_backend_t backend = NULL;
ggml_gallocr_t allocr = NULL;

using namespace std::chrono;

void init_backend() {
#ifdef GGML_USE_CUDA
	fprintf(stderr, "%s: using CUDA backend\n", __func__);
	backend = ggml_backend_cuda_init(0); // init device 0
	if (!backend) {
		fprintf(stderr, "%s: ggml_backend_cuda_init() failed\n", __func__);
	}
#endif

	if (!backend) {
		backend = ggml_backend_cpu_init();
	}
}

void init_mem_allocator() {
	allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
}

void predict() {
	// Record initial VRAM state
	size_t free_mem_start, total_mem;
	ggml_backend_cuda_get_device_memory(0, &free_mem_start, &total_mem);

	// create a context
	struct ggml_init_params params = {
		/*.mem_size   =*/ ggml_tensor_overhead() * GGML_DEFAULT_GRAPH_SIZE + ggml_graph_overhead(),
		/*.mem_buffer =*/ NULL,
		/*.no_alloc   =*/ true,
	};
	struct ggml_context* ctx = ggml_init(params);

	const int N = 1024 * 1024 * 500; // 500M

	ggml_type type = GGML_TYPE_BF16;

	// 1. Define the tensor variables
	struct ggml_tensor* a = ggml_new_tensor_1d(ctx, type, N); // 1000MB
	struct ggml_tensor* b = ggml_new_tensor_1d(ctx, type, N); // 1000MB

	// 2. Define the computation graph
	struct ggml_tensor* result = ggml_add(ctx, a, b);

	struct ggml_cgraph* gf = ggml_new_graph(ctx);
	ggml_build_forward_expand(gf, result);

	// 3. Allocate memory for the tensor variables, and assign the data
	ggml_gallocr_alloc_graph(allocr, gf);

	// Convert float data to ggml_fp16_t
	std::vector<ggml_fp16_t> a_data(N);
	std::vector<ggml_fp16_t> b_data(N);

	for (size_t i = 0; i < N; ++i) {
		a_data[i] = ggml_fp32_to_fp16(1.5f);
		b_data[i] = ggml_fp32_to_fp16(2.5f);
	}
	size_t size = N * ggml_type_size(GGML_TYPE_F16);
	printf("host mem usage: %lld MB\n", 2 * size / (1024 * 1024)); // one per array

	ggml_backend_tensor_set(a, a_data.data(), 0, ggml_nbytes(a));
	ggml_backend_tensor_set(b, b_data.data(), 0, ggml_nbytes(b));

	// 4. Run the computation, and read the result
	auto start = high_resolution_clock::now();
	ggml_backend_graph_compute(backend, gf);
	auto stop = high_resolution_clock::now();
	std::cout << "Time taken: " << duration_cast<milliseconds>(stop - start).count() << " ms" << std::endl;

	// Record final VRAM state
	size_t free_mem_end;
	ggml_backend_cuda_get_device_memory(0, &free_mem_end, &total_mem);

	// Calculate peak VRAM usage
	size_t peak_usage = free_mem_start - free_mem_end;
	printf("Peak VRAM usage: %f MB\n", peak_usage / (1024.0 * 1024.0));

	struct ggml_tensor* result_node = ggml_graph_node(gf, -1);  // get the last node in the graph

	std::cout << "Output type: " << result_node->type << std::endl;

	int n = ggml_nelements(result_node); // create an array to store the result data
	std::vector<ggml_fp16_t> result_data(n);

	// copy the data from the backend memory into the result array
	ggml_backend_tensor_get(result_node, result_data.data(), 0, ggml_nbytes(result_node));

	// print the data
	for (int i = 0; i < 10; i++) {
		std::cout << ggml_fp16_to_fp32(result_data[i]) << ", ";
	}
	std::cout << std::endl;

	// free the resources
	ggml_free(ctx);
}

void coremain() {

	init_backend();
	init_mem_allocator();

	predict();

	// free the resources
	ggml_gallocr_free(allocr);
	ggml_backend_free(backend);

}

#endif
