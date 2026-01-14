#pragma once
#include <ggml.h>
#include <unordered_map>
#include <vector>
#include <string>

namespace IceDiffusion {
	namespace Engine {
		class Module {
		public:
			~Module();
			void NamedParameters(std::vector<std::pair<std::string, ggml_tensor*>>& output, const std::string prefix = "");

		protected:
			Module(ggml_context* ctx) : m_context{ ctx } {
			
			}
			Module(Module&) = delete;
			Module(Module&&) = delete;

			void registerModule(std::string name, Module * module);
			void registerParams(std::string name, ggml_tensor* tensor);

			ggml_tensor* getParams(std::string name);
			template <typename T>
			T* getModule(std::string name) {
				auto found = m_nameToModules.find(name);
				if (found == m_nameToModules.end()) {
					return nullptr;
				}
				return static_cast<T*>(m_modules[found->second].second);
			}

			ggml_context* m_context = nullptr;
		private:
			// owner of module, remember to free
			std::vector<std::pair<std::string, Module*>> m_modules;
			std::unordered_map< std::string, uint32_t > m_nameToModules;
			std::vector<std::pair<std::string, ggml_tensor*>> m_params;
			std::unordered_map< std::string, uint32_t > m_nameToParams;
		};
	
		class Linear : public Module {
		public:
			Linear(ggml_context* ctx, int64_t in_features, int64_t out_features, bool bias = true, bool force_f32 = false, bool force_prec_f32 = false, float scale = 1.f);
			ggml_tensor* Forward(ggml_tensor* x);
		private:
			int64_t in_features;
			int64_t out_features;
			bool bias;
			bool force_f32;
			bool force_prec_f32;
			float scale;
		};
	}
}