#pragma once
#include <string>
#include <memory>
#include <map>
#include <vector>
#include <unordered_map>
#include "context.h"

namespace IceDiffusion {
	namespace Engine {
		class Tensor {
		public:
			enum DType {
				NVFP4, // e2m1 + e4m3
				FP16,
				BF16
			};

			~Tensor();

			static std::shared_ptr<Tensor> Create2D(Context* ctx, int64_t rows, int64_t cols);

			std::vector<int> GetShape() const;
			DType GetDType() const;

		private:
			Tensor() = default;
			void* m_tensor = nullptr;
		};

		class Module {
		public:
			Module(const std::string name);
			void GetAllParameters(std::unordered_map<std::string, Tensor*>& output, std::string prefix = "");
		protected:
			void registerModule(const std::string name, std::shared_ptr<Module> module);
			void registerParameter(const std::string name, std::shared_ptr<Tensor> tensor);
		private:
			const std::string m_name;
			std::unordered_map<std::string, std::shared_ptr<Module>> m_childrens;
			std::unordered_map<std::string, std::shared_ptr<Tensor>> m_parameters;
		};

		class Linear {
			
		};
	}
}