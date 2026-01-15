#pragma once
#include <vector>
#include <functional>
#include <chrono>
#include <ggml.h>
#include <ggml-cuda.h>
#include <ggml-cpu.h>
#include <spdlog/spdlog.h>

namespace IceDiffusion {
	namespace NN {
        class Context {
        private:
            std::vector<uint8_t> buf;
            ggml_context* ctx;

            ggml_backend_t backend;
            ggml_backend_buffer_type_t buft;
            size_t alignment;

            ggml_type prefer_type;

            ggml_tensor* one_tensor;
            //std::vector<ggml_tensor*> const_tensors;
        public:
            Context(ggml_type prefer_dtype = GGML_TYPE_F32) : prefer_type{ prefer_dtype } {
                std::size_t buf_size = ggml_tensor_overhead() * GGML_DEFAULT_GRAPH_SIZE + ggml_graph_overhead();
                buf.resize(buf_size);

                ggml_init_params params{
                    buf_size,
                    buf.data(),
                    true
                };

                ctx = ggml_init(params);

                backend = ggml_backend_cuda_init(0);
                if (!backend) {
                    spdlog::error("init cuda backend fail. use cpu instead.");
                    backend = ggml_backend_cpu_init();
                }
                buft = ggml_backend_get_default_buffer_type(backend);
                alignment = ggml_backend_buft_get_alignment(buft);

                one_tensor = ggml_new_tensor_1d(ctx, prefer_type, 1);
            }

            inline ggml_context* GetRawContext() const {
                return ctx;
            }

            inline ggml_backend_t GetRawBackend() const {
                return backend;
            }

            ggml_type GetPreferDType() const {
                return prefer_type;
            }

            ggml_tensor* CreateConstTensor(float value, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
                auto t = ggml_scale(ctx, one_tensor, value);                 // [1,]
                t = ggml_repeat_4d(ctx, t, ne0, ne1, ne2, ne3);  // [ne0, ne1, ne2, ne3]
                return t;
            }

            ggml_tensor* CreateI32Tensor1d(int64_t len) {
                return ggml_new_tensor_1d(ctx, GGML_TYPE_I32, len);
            }

            ggml_tensor* CreateTensor1d(int64_t len) {
                return ggml_new_tensor_1d(ctx, prefer_type, len);
            }

            ggml_cgraph* BuildGraph(ggml_tensor* result) {
                ggml_cgraph* gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, result);
                return gf;
            }

            std::chrono::milliseconds Compute(ggml_cgraph* graph) {
                auto start = std::chrono::high_resolution_clock::now();
                ggml_backend_graph_compute(backend, graph);
                auto stop = std::chrono::high_resolution_clock::now();
                return std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
            }

            void InitConstTensorsInBackend() {
                static ggml_bf16_t val = ggml_fp32_to_bf16(1.0f);
                if (one_tensor->buffer != nullptr) {
                    ggml_backend_tensor_set(one_tensor, &val, 0, ggml_nbytes(one_tensor));
                }

                //for (ggml_tensor* t : const_tensors) {
                //    switch (t->type) {
                //        case GGML_TYPE_BF16:
                //            static ggml_bf16_t val = ggml_fp32_to_bf16(1.0f);
                //            ggml_backend_tensor_set(t, &val, 0, ggml_nbytes(t));
                //            break;
                //        default:
                //            spdlog::error("Unknown type: {}", t->type);
                //            throw std::exception();
                //    }
                //}
            }
            

            ~Context() {
                if (backend) {
                    ggml_backend_free(backend);
                    backend = nullptr;
                }

                if (ctx) {
                    ggml_free(ctx);
                    ctx = nullptr;
                }
            }
        };
	}
}