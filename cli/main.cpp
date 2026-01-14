#include <iostream>
#include <icediffusion/filesystem/safetensors.h>
#include <icediffusion/tokenizer/prompt_parser.h>
#include <icediffusion/tokenizer/clip_tokenizer.h>
#include <icediffusion/icediffusion.h>

#include "idmain.cuh"
#include <cuda_runtime.h>

#define CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl; \
            std::exit(1); \
        } \
    } while (0)

void idmain() {
    const int nA = 1024;
    const int nB = 2048;
    const int nC = 1024;

    size_t sizeA = nA * sizeof(float);
    size_t sizeB = nB * sizeof(float);
    size_t sizeC = nC * sizeof(float);

    size_t maxAC = std::max(sizeA, sizeC);

    // ================= 显存池：B + max(A,C) =================

    float* d_pool = nullptr;
    CHECK(cudaMalloc(&d_pool, sizeB + maxAC));

    float* d_A_weights = d_pool;
    float* d_C_weights = d_pool;              // 复用 A
    float* d_B_weights = (float*)((char*)d_pool + maxAC);

    // ================= host 权重 =================

    float* hA = new float[nA];
    float* hB = new float[nB];
    float* hC = new float[nC];

    for (int i = 0; i < nA; i++) hA[i] = 1.f;
    for (int i = 0; i < nB; i++) hB[i] = 2.f;
    for (int i = 0; i < nC; i++) hC[i] = 3.f;

    // ================= streams =================

    cudaStream_t s_compute, s_memcpy;
    CHECK(cudaStreamCreate(&s_compute));
    CHECK(cudaStreamCreate(&s_memcpy));

    // ================= 上传 A / B 权重 =================

    CHECK(cudaMemcpy(d_A_weights, hA, sizeA, cudaMemcpyHostToDevice));
    //CHECK(cudaMemcpy(d_B_weights, hB, sizeB, cudaMemcpyHostToDevice));

    // ================= Modules =================

    Module A{ d_A_weights, nA };
    Module B{ d_B_weights, nB };
    Module C{ d_C_weights, nC };

    // ================= inputs / outputs =================

    float* d_inA, * d_outA;
    float* d_inB, * d_outB;
    float* d_inC, * d_outC;

    CHECK(cudaMalloc(&d_inA, sizeA));
    CHECK(cudaMalloc(&d_outA, sizeA));
    CHECK(cudaMalloc(&d_inB, sizeB));
    CHECK(cudaMalloc(&d_outB, sizeB));
    CHECK(cudaMalloc(&d_inC, sizeC));
    CHECK(cudaMalloc(&d_outC, sizeC));

    // ================= A 推理 =================

    A.infer(d_inA, d_outA, s_compute);
    CHECK(cudaMemcpyAsync(d_B_weights, hB, sizeB, cudaMemcpyHostToDevice, s_memcpy));

    CHECK(cudaStreamSynchronize(s_compute));
    CHECK(cudaStreamSynchronize(s_memcpy));

    // ================= B 推理 + C 权重上传（并行） =================

    // B kernel
    B.infer(d_inB, d_outB, s_compute);

    // C weights memcpy 到 A 的显存位置
    CHECK(cudaMemcpyAsync(
        d_C_weights, hC, sizeC,
        cudaMemcpyHostToDevice, s_memcpy
    ));

    // 等待二者完成
    CHECK(cudaStreamSynchronize(s_compute));
    CHECK(cudaStreamSynchronize(s_memcpy));

    // ================= C 推理 =================

    C.infer(d_inC, d_outC, s_compute);
    CHECK(cudaStreamSynchronize(s_compute));

    std::cout << "A -> B (overlap memcpy C) -> C done\n";

    // ================= cleanup =================

    cudaStreamDestroy(s_compute);
    cudaStreamDestroy(s_memcpy);

    cudaFree(d_pool);
    cudaFree(d_inA); cudaFree(d_outA);
    cudaFree(d_inB); cudaFree(d_outB);
    cudaFree(d_inC); cudaFree(d_outC);

    delete[] hA;
    delete[] hB;
    delete[] hC;
}

int main() {
	//idmain();
    coremain();
	return 0;

	//std::string str = "(<lora:haheya:2.5>)pdd(ab)cd, (t\\(tf, <fuck> h\n\nh <embedding: ii:1.5> wi:3.2)th\n333\nok(o,r\\)2:1.8)d, koq(ml)";
	std::string str = "a (((house:1.3)) [on] a (hill:0.5), sun, \n ([well]) (((sky))).)";
	//std::string str = "masterpiece, high quality, solo, 1boy, fox, anthro, male, furry male, ((beige body)), cute";
	std::cout << "Input:" << std::endl;
	std::cout << str << std::endl;

	IceDiffusion::Tokenizer::PromptParser parser;
	auto promptRet = parser.Parse(str);
	std::cout << "Prompts:" << std::endl;
	for (const auto& item : promptRet.prompts) {
		std::cout << '\"' << item.first << "\"\t" << item.second << std::endl;
	}
	std::cout << "Loras:" << std::endl;
	for (const auto& item : promptRet.loras) {
		std::cout << '\"' << item.first << "\"\t" << item.second << std::endl;
	}
	std::cout << "Embeddings:" << std::endl;
	for (const auto& item : promptRet.embeddings) {
		std::cout << '\"' << item.first << "\"\t" << item.second << std::endl;
	}


	IceDiffusion::Tokenizer::CLIPTokenizerForSD clip{ "F:\\Projects\\IceSandwich\\IceDiffusion\\assets\\sd1_tokenizer" };
	std::vector<uint32_t> inputTokenLen;
	auto clipRet = clip.Encode(promptRet.prompts, 77, nullptr, &inputTokenLen);
	printf("\n");

	return 0;
}