#pragma once
#include <icediffusion/utils/orderedmap.hpp>
#include "functions.hpp"
#include <ggml.h>
#include <string>
#include <vector>
#include <ggml-backend.h>
#include <ggml-alloc.h>
#include <unordered_map>

namespace IceDiffusion {
	namespace NN {

		class Module {
		public:
			~Module() {
				for (auto& module : m_modules) {
					delete module.second;
				}
				m_params.clear();
				m_modules.clear();
			}

			void NamedParameters(std::vector<std::pair<std::string, ggml_tensor*>>& output, const std::string prefix = "") {
                for (auto& param : m_params) {
                    output.push_back(std::make_pair(prefix + param.first, param.second));
                }
				for (auto& module : m_modules) {
					module.second->NamedParameters(output, prefix + module.first + ".");
				}
			}

            virtual void CreateParamTensors() {
                for (auto& module : m_modules) {
                    module.second->CreateParamTensors();
                }
            }

            const std::unordered_map<std::string, ggml_tensor*>& GetHiddenTensors() const { return m_hiddens; }

		protected:
			Module(Context* ctx) : m_context{ ctx } {

			}
			Module(Module&) = delete;
			Module(Module&&) = delete;

		protected:
			Context* m_context = nullptr;
			Utils::OrderedMap<std::string, Module*> m_modules;
			Utils::OrderedMap<std::string, ggml_tensor*> m_params;
            std::unordered_map<std::string, ggml_tensor*> m_hiddens;
		};

		class Linear : public Module {
        public:
            Linear(Context* ctx, int64_t in_features, int64_t out_features, bool bias = true) : Module{ ctx }, in_features{ in_features }, out_features{ out_features }, bias{ bias } {

			}

            virtual void CreateParamTensors() override {
                m_params["weight"] = ggml_new_tensor_2d(m_context->GetRawContext(), m_context->GetPreferDType(), in_features, out_features);
                if (bias) {
                    m_params["bias"] = ggml_new_tensor_1d(m_context->GetRawContext(), m_context->GetPreferDType(), out_features);
                }

                NN::Module::CreateParamTensors();
            }

			ggml_tensor* Forward(ggml_tensor* x) {
				ggml_tensor* w = m_params["weight"];
				x = ggml_mul_mat(m_context->GetRawContext(), w, x);

				if (auto& bias = m_params.find("bias"); bias != m_params.end()) {
					x = ggml_add(m_context->GetRawContext(), x, bias->second);
				}

				return x;
			}
        protected:
            int64_t in_features;
            int64_t out_features;
            bool bias;
		};

		class MultiheadAttention : public NN::Module {
		public:
			MultiheadAttention(Context* ctx, int64_t embed_dim, int64_t n_head, bool qkv_proj_bias = true, bool out_proj_bias = true, bool proj_in = false) : NN::Module{ ctx }, embed_dim(embed_dim), n_head(n_head), proj_in(proj_in) {
				// 创建模块
				if (proj_in) {
					m_modules["in_proj"] = new Linear(m_context, embed_dim, embed_dim * 3, qkv_proj_bias);
				}
				else {
					m_modules["q_proj"] = new Linear(m_context, embed_dim, embed_dim, qkv_proj_bias);
					m_modules["k_proj"] = new Linear(m_context, embed_dim, embed_dim, qkv_proj_bias);
					m_modules["v_proj"] = new Linear(m_context, embed_dim, embed_dim, qkv_proj_bias);
				}
				m_modules["out_proj"] = new Linear(m_context, embed_dim, embed_dim, out_proj_bias);
			}

			// x: [N, n_token, embed_dim]
			struct ggml_tensor* Forward(struct ggml_tensor* x, bool mask = false) {
				// 获取输出投影模块
				auto out_proj = static_cast<Linear*>(m_modules["out_proj"]);

				ggml_tensor* q;
				ggml_tensor* k;
				ggml_tensor* v;

				// 根据 proj_in 的值选择不同的投影方式
				if (proj_in) {
					auto in_proj = static_cast<Linear*>(m_modules["in_proj"]);
					auto qkv = in_proj->Forward(x);
					auto qkv_vec = split_qkv(qkv);
					q = qkv_vec[0];
					k = qkv_vec[1];
					v = qkv_vec[2];
				}
				else {
					auto q_proj = static_cast<Linear*>(m_modules["q_proj"]);
					auto k_proj = static_cast<Linear*>(m_modules["k_proj"]);
					auto v_proj = static_cast<Linear*>(m_modules["v_proj"]);

					q = q_proj->Forward(x);
					k = k_proj->Forward(x);
					v = v_proj->Forward(x);
				}

				// 使用注意力机制计算结果
				x = attention(q, k, v, n_head, nullptr, mask);  // [N, n_token, embed_dim]

				// 最后经过输出投影
				x = out_proj->Forward(x);  // [N, n_token, embed_dim]
				return x;
			}

		protected:
            // qkv: [N, L, 3*C]
            // return: ([N, L, C], [N, L, C], [N, L, C])
            std::vector<struct ggml_tensor*> split_qkv(struct ggml_tensor* qkv) {
                ggml_context* ctx = m_context->GetRawContext();
                qkv = ggml_reshape_4d(ctx, qkv, qkv->ne[0] / 3, 3, qkv->ne[1], qkv->ne[2]);  // [N, L, 3, C]
                qkv = ggml_cont(ctx, ggml_permute(ctx, qkv, 0, 3, 1, 2));                    // [3, N, L, C]

                int64_t offset = qkv->nb[2] * qkv->ne[2];
                auto q = ggml_view_3d(ctx, qkv, qkv->ne[0], qkv->ne[1], qkv->ne[2], qkv->nb[1], qkv->nb[2], offset * 0);  // [N, L, C]
                auto k = ggml_view_3d(ctx, qkv, qkv->ne[0], qkv->ne[1], qkv->ne[2], qkv->nb[1], qkv->nb[2], offset * 1);  // [N, L, C]
                auto v = ggml_view_3d(ctx, qkv, qkv->ne[0], qkv->ne[1], qkv->ne[2], qkv->nb[1], qkv->nb[2], offset * 2);  // [N, L, C]
                return { q, k, v };
            }

            // q: [N, L_q, C(n_head*d_head)] or [N*n_head, L_q, d_head]
            // k: [N, L_k, n_kv_head*d_head] or [N*n_kv_head, L_k, d_head]
            // v: [N, L_k, n_kv_head*d_head] or [N, L_k, n_kv_head, d_head]
            // mask: [N, L_q, L_k]
            // return: [N, L_q, C]
            struct ggml_tensor* attention(struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v, int64_t n_head, struct ggml_tensor* mask = nullptr, bool diag_mask_inf = false, bool skip_reshape = false, bool flash_attn = false, float kv_scale = 1.0f) {  // avoid overflow
                int64_t L_q;
                int64_t L_k;
                int64_t C;
                int64_t N;
                int64_t d_head;
                int64_t n_kv_head;
                ggml_context* ctx = m_context->GetRawContext();
                if (!skip_reshape) {
                    L_q = q->ne[1];
                    L_k = k->ne[1];
                    C = q->ne[0];
                    N = q->ne[2];
                    d_head = C / n_head;
                    n_kv_head = k->ne[0] / d_head;

                    q = ggml_reshape_4d(ctx, q, d_head, n_head, L_q, N);       // [N, L_q, n_head, d_head]
                    q = MakeContiguous(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // [N, n_head, L_q, d_head]
                    q = ggml_reshape_3d(ctx, q, d_head, L_q, n_head * N);      // [N * n_head, L_q, d_head]

                    k = ggml_reshape_4d(ctx, k, d_head, n_kv_head, L_k, N);    // [N, L_k, n_kv_head, d_head]
                    k = MakeContiguous(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));  // [N, n_kv_head, L_k, d_head]
                    k = ggml_reshape_3d(ctx, k, d_head, L_k, n_kv_head * N);   // [N * n_kv_head, L_k, d_head]

                    v = ggml_reshape_4d(ctx, v, d_head, n_kv_head, L_k, N);  // [N, L_k, n_kv_head, d_head]
                }
                else {
                    L_q = q->ne[1];
                    L_k = k->ne[1];
                    d_head = v->ne[0];
                    N = v->ne[3];
                    n_kv_head = k->ne[2] / N;
                    C = d_head * n_head;
                }

                float scale = (1.0f / sqrt((float)d_head));

                int kv_pad = 0;
                ggml_tensor* kqv = nullptr;

                auto build_kqv = [&](ggml_tensor* q_in, ggml_tensor* k_in, ggml_tensor* v_in, ggml_tensor* mask_in) -> ggml_tensor* {
                    if (kv_pad != 0) {
                        k_in = ggml_pad(ctx, k_in, 0, kv_pad, 0, 0);
                    }
                    if (kv_scale != 1.0f) {
                        k_in = ggml_scale(ctx, k_in, kv_scale);
                    }
                    k_in = ggml_cast(ctx, k_in, GGML_TYPE_F16);

                    v_in = MakeContiguous(ctx, ggml_permute(ctx, v_in, 0, 2, 1, 3));
                    v_in = ggml_reshape_3d(ctx, v_in, d_head, L_k, n_kv_head * N);
                    if (kv_pad != 0) {
                        v_in = ggml_pad(ctx, v_in, 0, kv_pad, 0, 0);
                    }
                    if (kv_scale != 1.0f) {
                        v_in = ggml_scale(ctx, v_in, kv_scale);
                    }
                    v_in = ggml_cast(ctx, v_in, GGML_TYPE_F16);

                    if (mask_in != nullptr) {
                        mask_in = ggml_transpose(ctx, mask_in);
                    }
                    else {
                        if (kv_pad > 0) {
                            mask_in = m_context->CreateConstTensor(0.0f, L_k, L_q, 1, 1);
                            auto pad_tensor = m_context->CreateConstTensor(-INFINITY, kv_pad, L_q, 1, 1);
                            mask_in = ggml_concat(ctx, mask_in, pad_tensor, 0);
                        }
                    }

                    if (mask_in != nullptr) {
                        // the need for padding got removed in ggml 4767bda
                        // ensure we can still use the old version for now
#ifdef GGML_KQ_MASK_PAD
                        int mask_pad = 0;
                        if (mask_in->ne[1] % GGML_KQ_MASK_PAD != 0) {
                            mask_pad = GGML_PAD(L_q, GGML_KQ_MASK_PAD) - mask_in->ne[1];
                        }
                        if (mask_pad > 0) {
                            mask_in = ggml_pad(ctx, mask_in, 0, mask_pad, 0, 0);
                        }
#endif
                        mask_in = ggml_cast(ctx, mask_in, GGML_TYPE_F16);
                    }

                    auto out = ggml_flash_attn_ext(ctx, q_in, k_in, v_in, mask_in, scale / kv_scale, 0, 0);
                    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
                    if (kv_scale != 1.0f) {
                        out = ggml_scale(ctx, out, 1.0f / kv_scale);
                    }
                    return out;
                    };

                if (flash_attn) {
                    // LOG_DEBUG("attention_ext L_q:%d L_k:%d n_head:%d C:%d d_head:%d N:%d", L_q, L_k, n_head, C, d_head, N);
                    bool can_use_flash_attn = true;
                    if (can_use_flash_attn && L_k % 256 != 0) {
                        kv_pad = GGML_PAD(L_k, 256) - L_k;
                    }

                    if (mask != nullptr) {
                        // TODO: figure out if we can bend t5 to work too
                        can_use_flash_attn = can_use_flash_attn && mask->ne[3] == 1;
                    }

                    if (can_use_flash_attn) {
                        kqv = build_kqv(q, k, v, mask);
                        if (!ggml_backend_supports_op(m_context->GetRawBackend(), kqv)) {
                            kqv = nullptr;
                        }
                        else {
                            kqv = ggml_view_3d(ctx, kqv, d_head, n_head, L_q, kqv->nb[1], kqv->nb[2], 0);
                        }
                    }
                }

                if (kqv == nullptr) {
                    // if (flash_attn) {
                    //     LOG_DEBUG("fallback to default attention, L_q:%d L_k:%d n_head:%d C:%d d_head:%d N:%d", L_q, L_k, n_head, C, d_head, N);
                    // }
                    v = MakeContiguous(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [N, n_kv_head, d_head, L_k]
                    v = ggml_reshape_3d(ctx, v, L_k, d_head, n_kv_head * N);   // [N * n_kv_head, d_head, L_k]

                    auto kq = ggml_mul_mat(ctx, k, q);  // [N * n_head, L_q, L_k]
                    kq = ggml_scale_inplace(ctx, kq, scale);
                    if (mask) {
                        kq = ggml_add_inplace(ctx, kq, mask);
                    }
                    if (diag_mask_inf) {
                        kq = ggml_diag_mask_inf_inplace(ctx, kq, 0);
                    }
                    kq = ggml_soft_max_inplace(ctx, kq);

                    kqv = ggml_mul_mat(ctx, v, kq);  // [N * n_head, L_q, d_head]

                    kqv = ggml_reshape_4d(ctx, kqv, d_head, L_q, n_head, N);  // [N, n_head, L_q, d_head]
                    kqv = ggml_permute(ctx, kqv, 0, 2, 1, 3);                 // [N, L_q, n_head, d_head]
                }

                kqv = MakeContiguous(ctx, kqv);
                kqv = ggml_reshape_3d(ctx, kqv, d_head * n_head, L_q, N);  // [N, L_q, C]

                return kqv;
            }

		protected:
			int64_t embed_dim;
			int64_t n_head;
			bool proj_in;
		};


		class LayerNorm : public NN::Module {
		public:
			LayerNorm(Context* ctx, int64_t normalized_shape, float eps = 1e-05f, bool bias = true) : NN::Module{ ctx }, eps(eps), normalized_shape(normalized_shape), bias(bias) {
				
			}

            virtual void CreateParamTensors() override {
                // 初始化参数
                m_params["weight"] = ggml_new_tensor_1d(m_context->GetRawContext(), m_context->GetPreferDType(), normalized_shape);
                if (bias) {
                    m_params["bias"] = ggml_new_tensor_1d(m_context->GetRawContext(), m_context->GetPreferDType(), normalized_shape);
                }

                NN::Module::CreateParamTensors();
            }

			struct ggml_tensor* Forward(struct ggml_tensor* x) {
				struct ggml_tensor* w = m_params["weight"];
				auto b = m_params.find("bias");
                ggml_context* ctx = m_context->GetRawContext();

				// 执行LayerNorm操作
				x = ggml_norm(ctx, x, eps);
				x = ggml_mul_inplace(ctx, x, w);
				if (b != m_params.end()) {
					x = ggml_add_inplace(ctx, x, b->second);
				}
				return x;
			}

		protected:
			float eps;
            int64_t normalized_shape;
            bool bias;
		};



	}
}