#pragma once
#include <vector>
#include <functional>

namespace IceDiffusion {
	namespace NN {
        struct Context {
            ggml_context* ctx;
            ggml_backend* backend;

            std::vector<std::function<void()>> init;
        };
	}
}