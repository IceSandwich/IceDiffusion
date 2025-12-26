#pragma once
#include <string>
#include <memory>
#include <map>
#include <vector>

namespace IceDiffusion {
	namespace Layers {
		class Tensor {
		public:
			enum DType {
				NVFP4, // e2m1 + e4m3
				FP16,
				BF16
			};

			Tensor() = default;

			std::vector<int> GetShape() const;
			DType GetDType() const;

			template<typename T>
			T* GetData();  // Õ∆¿Ì”√
		};

		class Module {
		public:
			Module(const std::string name);
		protected:
			void registerModule(const std::string name, std::shared_ptr<Module> module);
			void registerParameter(const std::string name, std::shared_ptr<Tensor> tensor);
		private:
			const std::string m_name;
			std::map<std::string, std::shared_ptr<Module>> m_childrens;
			std::map<std::string, std::shared_ptr<Tensor>> m_parameters;
		};

		class Linear {
			
		};
	}
}