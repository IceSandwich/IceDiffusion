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
        static bool ggml_is_view_op(enum ggml_op op) {
            return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
        }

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

            ggml_object* context_state = nullptr;

            ggml_backend_buffer_t weight_vram = nullptr;
            ggml_backend_buffer_t middletensors_vram = nullptr;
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

            ~Context() {
                if (weight_vram) {
                    ggml_backend_buffer_free(weight_vram);
                    weight_vram = nullptr;
                }

                if (middletensors_vram) {
                    ggml_backend_buffer_free(middletensors_vram);
                    middletensors_vram = nullptr;
                }

                if (backend) {
                    ggml_backend_free(backend);
                    backend = nullptr;
                }

                if (ctx) {
                    ggml_free(ctx);
                    ctx = nullptr;
                }
            }

            inline ggml_context* GetRawContext() const {
                return ctx;
            }

            void StoreContextState() {
                context_state = icediffusion_context_get_last_object(ctx);
            }

            void RestoreContextState() {
                if (context_state == nullptr) {
                    throw std::exception("context state is null! Should call StoreContextState before calling RestoreContextState");
                }

                icediffusion_context_clear_objects_after(ctx, context_state);
            }

            std::vector<ggml_tensor*> GetTensorsAfterContextState() {
                if (context_state == nullptr) {
                    throw std::exception("context state is null! Should call StoreContextState before calling RestoreContextState");
                }

                std::vector<ggml_tensor*> ret;
                for (ggml_object* cur = context_state; (cur = icediffusion_get_next_tensor_in_ctx_buffer(cur)) != nullptr; ) {
                    ret.push_back(icediffusion_object_to_tensor(ctx, cur));
                }

                return ret;
            }

            std::size_t GetAllocSize(const std::vector<ggml_tensor*>& tensors) {
                std::size_t ret = 0;
                for (const ggml_tensor* t : tensors) {
                    if (ggml_is_view_op(t->op)) continue;
                    ret += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
                }
                return ret;
            }

            std::size_t GetAllocSize(const std::vector<std::pair<std::string, ggml_tensor*>>& tensors) {
                std::size_t ret = 0;
                for (const std::pair<std::string, ggml_tensor*>& t : tensors) {
                    if (ggml_is_view_op(t.second->op)) continue;
                    ret += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t.second), alignment);
                }
                return ret;
            }

            void AllocWeightBuffer(std::size_t size) {
                std::size_t total_size = size;
                total_size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, one_tensor), alignment);
                weight_vram = ggml_backend_alloc_buffer(backend, total_size);
            }

            // pass 0 and true to free middlebuffer
            void AllocOrReallocMiddleBuffer(std::size_t size, bool force_to_free = false) {
                if (middletensors_vram != nullptr) {
                    std::size_t old = ggml_backend_buffer_get_size(middletensors_vram);
                    if (old >= size && !force_to_free) return;
                    ggml_backend_buffer_free(middletensors_vram);
                    middletensors_vram = nullptr;
                }
                if (size > 0) {
                    middletensors_vram = ggml_backend_alloc_buffer(backend, size);
                }
            }

            bool AssignWeightTensors(std::vector<std::pair<std::string, ggml_tensor*>>& tensors) {
                ggml_tallocr alloc = ggml_tallocr_new(weight_vram);
                if (ggml_status status = ggml_tallocr_alloc(&alloc, one_tensor); status != GGML_STATUS_SUCCESS) {
                    return false;
                }
                for (auto& t : tensors) {
                    if (ggml_is_view_op(t.second->op)) continue;
                    ggml_status status = ggml_tallocr_alloc(&alloc, t.second);
                    if (status != GGML_STATUS_SUCCESS) {
                        return false;
                    }
                }
                return true;
            }

            bool AssignMiddleTensors(std::vector<ggml_tensor*>& tensors) {
                ggml_tallocr alloc = ggml_tallocr_new(middletensors_vram);
                for (auto& t : tensors) {
                    if (ggml_is_view_op(t->op)) continue;
                    ggml_status status = ggml_tallocr_alloc(&alloc, t);
                    if (status != GGML_STATUS_SUCCESS) {
                        return false;
                    }
                }
                return true;
            }

            void ForeachTensors(std::function<void(ggml_tensor*)> callback) {
                for (ggml_tensor* t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (t == one_tensor) continue;
                    callback(t);
                }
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
            
        };
	}
}