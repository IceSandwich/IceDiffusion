#include "module.h"
#include <iterator>

namespace IceDiffusion::Engine {
	Module::~Module() {
		for (auto& param : m_params) {
			
		}
		for (auto& module : m_modules) {
			delete module.second;
		}
		m_params.clear();
		m_modules.clear();
	}

	void Module::NamedParameters(std::vector<std::pair<std::string, ggml_tensor*>>& output, const std::string prefix)
	{
		std::copy(m_params.begin(), m_params.end(), std::back_inserter(output));
		for (auto& module : m_modules) {
			module.second->NamedParameters(output, prefix + module.first + ".");
		}
	}

	void Module::registerModule(std::string name, Module* module) {
		m_nameToModules.emplace(std::make_pair(name, m_modules.size()));
		m_modules.push_back(std::make_pair(name, module));
	}

	void Module::registerParams(std::string name, ggml_tensor* tensor) {
		m_nameToParams.emplace(std::make_pair(name, m_params.size()));
		m_params.push_back(std::make_pair(name, tensor));
	}

	ggml_tensor* Module::getParams(std::string name) {
		auto found = m_nameToParams.find(name);
		if (found == m_nameToParams.end()) {
			return nullptr;
		}
		return m_params[found->second].second;
	}

	Linear::Linear(ggml_context* ctx, int64_t in_features, int64_t out_features, bool bias, bool force_f32, bool force_prec_f32, float scale)
		: Module{ ctx }, in_features(in_features), out_features(out_features), bias(bias), force_f32(force_f32), force_prec_f32(force_prec_f32), scale(scale)
	{

	}

	ggml_tensor* Linear::Forward(ggml_tensor* x) {
		struct ggml_tensor* w = getParams("weight");
		struct ggml_tensor* b = nullptr;
		if (bias) {
			b = getParams("bias");
		}

		ggml_context* ctx = m_context;
		if (scale != 1.f) {
			x = ggml_scale(ctx, x, scale);
		}
		if (x->ne[2] * x->ne[3] > 1024) {
			// workaround: avoid ggml cuda error
			int64_t ne2 = x->ne[2];
			int64_t ne3 = x->ne[3];
			x = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1] * x->ne[2] * x->ne[3]);
			x = ggml_mul_mat(ctx, w, x);
			if (force_prec_f32) {
				ggml_mul_mat_set_prec(x, GGML_PREC_F32);
			}
			x = ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1] / ne2 / ne3, ne2, ne3);
		}
		else {
			x = ggml_mul_mat(ctx, w, x);
			if (force_prec_f32) {
				ggml_mul_mat_set_prec(x, GGML_PREC_F32);
			}
		}
		if (scale != 1.f) {
			x = ggml_scale(ctx, x, 1.f / scale);
		}
		if (b != nullptr) {
			x = ggml_add_inplace(ctx, x, b);
		}
		return x;
	}


}