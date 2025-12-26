#include <IceDIffusionCore/layer.h>

namespace IceDiffusion::Layers {
	Module::Module(const std::string name): m_name{ name } {

	}

	void Module::registerModule(const std::string name, std::shared_ptr<Module> module) {
		m_childrens.emplace(std::make_pair(name, module));
	}

	void Module::registerParameter(const std::string name, std::shared_ptr<Tensor> tensor) {
		m_parameters.emplace(std::make_pair(name, tensor));
	}




}