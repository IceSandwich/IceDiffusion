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
	}
}