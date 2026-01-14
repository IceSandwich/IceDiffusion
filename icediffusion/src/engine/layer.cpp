#include <icediffusion/engine/layer.h>
#include <ggml.h>
#include <spdlog/spdlog.h>

namespace IceDiffusion::Engine {
	Tensor::Tensor() {
		
	}


	Module::Module(const std::string name): m_name{ name } {
		
	}

	void Module::registerModule(const std::string name, std::shared_ptr<Module> module) {
		m_childrens.emplace(std::make_pair(name, module));
	}

	void Module::registerParameter(const std::string name, std::shared_ptr<Tensor> tensor) {
		m_parameters.emplace(std::make_pair(name, tensor));
	}

	void Module::GetAllParameters(std::unordered_map<std::string, Tensor*>& output, std::string prefix) {
		if (m_name.empty()) {
			spdlog::error("[Module] One of modules in {} has no name.", prefix);
			return;
		}

		for (auto& [k, v] : m_parameters) {
			output.emplace(std::make_pair(k, *v));
		}

		for (auto& [k, v] : m_childrens) {
			v->GetAllParameters(output, prefix + m_name + ".");
		}
	}


}