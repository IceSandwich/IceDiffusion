#pragma once
#include "../nn/context.hpp"
#include <ggml.h>
#include <vector>
namespace IceDiffusion {
	namespace Utils {
		std::vector<float> CopyTensorFromBackend(NN::Context* ctx, ggml_tensor* tensor) {
			std::vector<float> out_data(ggml_nelements(tensor));

			// bring the data from the backend memory
			ggml_backend_tensor_get(tensor, out_data.data(), 0, ggml_nbytes(tensor));
			return out_data;
		}
	}
}