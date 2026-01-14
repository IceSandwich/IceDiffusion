#pragma once
#include <ggml.h>
#include "context.hpp"

namespace IceDiffusion {
	namespace NN {
        static struct ggml_tensor* MakeContiguous(ggml_context* ctx, struct ggml_tensor* x) {
            if (ggml_is_contiguous(x)) {
                return x;
            }
            return ggml_cont(ctx, x);
        }

        struct ggml_tensor* Full(Context* ctx, ggml_type type, float value, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
            auto one = ggml_new_tensor_1d(ctx->ctx, type, 1);
            auto t = ggml_scale(ctx->ctx, one, value);                 // [1,]
            t = ggml_repeat_4d(ctx->ctx, t, ne0, ne1, ne2, ne3);  // [ne0, ne1, ne2, ne3]

            static std::vector<float> one_vec = { 1.f };
            ctx->init.push_back([backend=ctx->backend, one]() {
                ggml_backend_tensor_set(one, one_vec.data(), 0, ggml_nbytes(one));
            });

            return t;
        }

        static ggml_tensor* Zeros(Context* ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
            return Full(ctx, type, 0.f, ne0, ne1, ne2, ne3);
        }
	}
}