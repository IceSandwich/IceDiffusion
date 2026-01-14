#pragma once
#include "../nn/module.hpp"
#include <spdlog/spdlog.h>

namespace IceDiffusion {
	namespace TextModel {

        struct CLIPMLP : public NN::Module {
        protected:
            bool use_gelu;

        public:
            CLIPMLP(NN::Context* ctx, int64_t d_model, int64_t intermediate_size, ggml_type type) : NN::Module{ ctx } {
                m_modules["fc1"] = new NN::Linear(m_context, d_model, intermediate_size, type);
                m_modules["fc2"] = new NN::Linear(m_context, intermediate_size, d_model, type);

                if (d_model == 1024 || d_model == 1280) {  // SD 2.x
                    use_gelu = true;
                }
                else {  // SD 1.x
                    use_gelu = false;
                }
            }

            struct ggml_tensor* Forward(struct ggml_tensor* x) {
                // x: [N, n_token, d_model]
                NN::Linear* fc1 = static_cast<NN::Linear*>(m_modules["fc1"]);
                NN::Linear* fc2 = static_cast<NN::Linear*>(m_modules["fc2"]);

                x = fc1->Forward(x);
                if (use_gelu) {
                    x = ggml_gelu_inplace(m_context->ctx, x);
                }
                else {
                    x = ggml_gelu_quick_inplace(m_context->ctx, x);
                }
                x = fc2->Forward(x);
                return x;
            }
        };

        struct CLIPLayer : public NN::Module {
        protected:
            int64_t d_model;  // hidden_size/embed_dim
            int64_t n_head;
            int64_t intermediate_size;

        public:
            CLIPLayer(NN::Context* ctx, int64_t d_model, int64_t n_head, int64_t intermediate_size, ggml_type type, bool proj_in = false) : NN::Module{ ctx }, d_model(d_model), n_head(n_head), intermediate_size(intermediate_size) {
                m_modules["self_attn"] = new NN::MultiheadAttention(ctx, d_model, n_head, type, true, true, proj_in);

                m_modules["layer_norm1"] = new NN::LayerNorm(ctx, d_model, type);
                m_modules["layer_norm2"] = new NN::LayerNorm(ctx, d_model, type);

                m_modules["mlp"] = new CLIPMLP(ctx, d_model, intermediate_size, type);
            }

            struct ggml_tensor* Forward(struct ggml_tensor* x, bool mask = true) {
                // x: [N, n_token, d_model]
                auto self_attn = static_cast<NN::MultiheadAttention*>(m_modules["self_attn"]);
                auto layer_norm1 = static_cast<NN::LayerNorm*>(m_modules["layer_norm1"]);
                auto layer_norm2 = static_cast<NN::LayerNorm*>(m_modules["layer_norm2"]);
                auto mlp = static_cast<CLIPMLP*>(m_modules["mlp"]);

                x = ggml_add(m_context->ctx, x, self_attn->Forward(layer_norm1->Forward(x), mask));
                x = ggml_add(m_context->ctx, x, mlp->Forward(layer_norm2->Forward(x)));
                return x;
            }
        };

        struct CLIPEncoder : public NN::Module {
        protected:
            int64_t n_layer;

        public:
            CLIPEncoder(NN::Context* ctx, int64_t n_layer, int64_t d_model, int64_t n_head, int64_t intermediate_size, ggml_type type, bool proj_in = false) : NN::Module{ ctx }, n_layer(n_layer) {
                for (int i = 0; i < n_layer; i++) {
                    std::string name = "layers." + std::to_string(i);
                    m_modules[name] = new CLIPLayer(m_context, d_model, n_head, intermediate_size, type, proj_in);
                }
            }

            struct ggml_tensor* Forward(struct ggml_tensor* x, int clip_skip = -1, bool mask = true) {
                // x: [N, n_token, d_model]
                int layer_idx = n_layer - 1;
                // LOG_DEBUG("clip_skip %d", clip_skip);
                if (clip_skip > 0) {
                    layer_idx = n_layer - clip_skip;
                }

                for (int i = 0; i < n_layer; i++) {
                    // LOG_DEBUG("layer %d", i);
                    if (i == layer_idx + 1) {
                        break;
                    }
                    std::string name = "layers." + std::to_string(i);
                    auto layer = static_cast<CLIPLayer*>(m_modules[name]);
                    x = layer->Forward(x, mask);  // [N, n_token, d_model]
                    // LOG_DEBUG("layer %d", i);
                }
                return x;
            }
        };

		class CLIPEmbeddings : public NN::Module {
		public:
			CLIPEmbeddings(NN::Context* ctx, uint32_t embed_dim, ggml_type type, uint32_t vocab_size = 49408, uint32_t num_positions = 77) : NN::Module{ ctx } {
				m_params["token_embedding.weight"] = ggml_new_tensor_2d(m_context->ctx, type, embed_dim, vocab_size);
				m_params["position_embedding.weight"] = ggml_new_tensor_2d(m_context->ctx, type, embed_dim, num_positions);
			}

			struct ggml_tensor* Forward(struct ggml_tensor* input_ids, struct ggml_tensor* custom_embed_weight = nullptr) {
				// input_ids: [N, n_token]
				ggml_tensor* token_embed_weight = m_params["token_embedding.weight"];
				ggml_tensor* position_embed_weight = m_params["position_embedding.weight"];
                ggml_context* ctx = m_context->ctx;

				GGML_ASSERT(input_ids->ne[0] == position_embed_weight->ne[1]);
				input_ids = ggml_reshape_3d(ctx, input_ids, input_ids->ne[0], 1, input_ids->ne[1]);
				ggml_tensor* token_embedding = ggml_get_rows(ctx, custom_embed_weight != NULL ? custom_embed_weight : token_embed_weight, input_ids);
				token_embedding = ggml_reshape_3d(ctx, token_embedding, token_embedding->ne[0], token_embedding->ne[1], token_embedding->ne[3]);

				// token_embedding + position_embedding
				ggml_tensor* x = ggml_add(ctx, token_embedding, position_embed_weight);  // [N, n_token, embed_dim]
				return x;
			}
		};

        class CLIPTextModel : public NN::Module {
        public:
            enum CLIPVersion {
                OPENAI_CLIP_VIT_L_14,   // SD 1.x and SDXL
                OPEN_CLIP_VIT_H_14,     // SD 2.x
                OPEN_CLIP_VIT_BIGG_14,  // SDXL
            };

            class Graph {
            public:
                Graph(NN::Context* ctx, ggml_cgraph* graph, ggml_tensor* input_ids, ggml_tensor* output) : m_ctx{ ctx }, m_graph{ graph }, m_input_ids{ input_ids }, m_output{ output } {
                    
                }

                ggml_tensor* Compute(std::vector<int>& input_ids, std::size_t offset = 0) {
                    ggml_backend_tensor_set(m_input_ids, input_ids.data() + offset, 0, 77 * sizeof(int));
                    ggml_status status = ggml_backend_graph_compute(m_ctx->backend, m_graph);
                    if (status != GGML_STATUS_SUCCESS) {
                        spdlog::error("failed to compute graph.");
                        return nullptr;
                    }
                    return m_output;
                }
            private:
                NN::Context* m_ctx;
                ggml_cgraph* m_graph;
                ggml_tensor* m_input_ids; 
                ggml_tensor* m_output;
            };

        public:
            CLIPVersion version = OPENAI_CLIP_VIT_L_14;
            // network hparams
            int32_t vocab_size = 49408;
            int32_t n_token = 77;  // max_position_embeddings
            int32_t hidden_size = 768;
            int32_t intermediate_size = 3072;
            int32_t n_head = 12;
            int32_t n_layer = 12;    // num_hidden_layers
            int32_t projection_dim = 1280;  // only for OPEN_CLIP_VIT_BIGG_14
            bool with_final_ln = true;

            CLIPTextModel(NN::Context* ctx, ggml_type type, CLIPVersion version = OPENAI_CLIP_VIT_L_14, bool with_final_ln = true, bool proj_in = false) : NN::Module{ ctx }, version(version), with_final_ln(with_final_ln) {
                if (version == OPEN_CLIP_VIT_H_14) {
                    hidden_size = 1024;
                    intermediate_size = 4096;
                    n_head = 16;
                    n_layer = 24;
                }
                else if (version == OPEN_CLIP_VIT_BIGG_14) {  // CLIPTextModelWithProjection
                    hidden_size = 1280;
                    intermediate_size = 5120;
                    n_head = 20;
                    n_layer = 32;
                }

                m_modules["transformer.text_model.embeddings"] = new CLIPEmbeddings(m_context, hidden_size, type, vocab_size, n_token);
                m_modules["transformer.text_model.encoder"] = new CLIPEncoder(m_context, n_layer, hidden_size, n_head, intermediate_size, type, proj_in);
                m_modules["transformer.text_model.final_layer_norm"] = new NN::LayerNorm(m_context, hidden_size, type);

                m_params["text_projection"] = ggml_new_tensor_2d(m_context->ctx, type, projection_dim, hidden_size);
                
                m_hiddens["input_ids"] = ggml_new_tensor_1d(m_context->ctx, GGML_TYPE_I32, 77);
                m_hiddens["output"] = Forward(m_hiddens["input_ids"]);
            }

            struct ggml_tensor* Forward(struct ggml_tensor* input_ids, struct ggml_tensor* tkn_embeddings = nullptr, size_t max_token_idx = 0, bool return_pooled = false, int clip_skip = -1) {
                // input_ids: [N, n_token]
                auto embeddings = static_cast<CLIPEmbeddings*>(m_modules["transformer.text_model.embeddings"]);
                auto encoder = static_cast<CLIPEncoder*>(m_modules["transformer.text_model.encoder"]);
                auto final_layer_norm = static_cast<NN::LayerNorm*>(m_modules["transformer.text_model.final_layer_norm"]);

                auto x = embeddings->Forward(input_ids, tkn_embeddings);  // [N, n_token, hidden_size]
                x = encoder->Forward(x, return_pooled ? -1 : clip_skip, true);
                if (return_pooled || with_final_ln) {
                    x = final_layer_norm->Forward(x);
                }

                if (return_pooled) {
                    auto text_projection = m_params["text_projection"];
                    ggml_tensor* pooled = ggml_view_1d(m_context->ctx, x, hidden_size, x->nb[1] * max_token_idx);
                    if (text_projection != nullptr) {
                        pooled = ggml_ext_linear(pooled, text_projection, nullptr);
                    }
                    else {
                        spdlog::debug("identity projection");
                    }
                    return pooled;  // [hidden_size, 1, 1]
                }

                return x;  // [N, n_token, hidden_size]
            }

            Graph BuildGraph() {
                ggml_tensor* input_ids = m_hiddens["input_ids"];
                ggml_tensor* output = m_hiddens["output"];

                ggml_cgraph* gf = ggml_new_graph(m_context->ctx);
                ggml_build_forward_expand(gf, output);

                return Graph(m_context, gf, input_ids, output);
            }

        protected:
            struct ggml_tensor* ggml_ext_linear(struct ggml_tensor* x, struct ggml_tensor* w, struct ggml_tensor* b, bool force_prec_f32 = false, float scale = 1.f) {
                ggml_context* ctx = m_context->ctx;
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
        };


	}
}