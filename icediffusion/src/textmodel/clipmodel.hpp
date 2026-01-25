#pragma once
#include "../nn/module.hpp"
#include <spdlog/spdlog.h>

namespace IceDiffusion {
	namespace TextModel {

        struct CLIPMLP : public NN::Module {
        protected:
            bool use_gelu;

        public:
            CLIPMLP(NN::Context* ctx, int64_t d_model, int64_t intermediate_size) : NN::Module{ ctx } {
                m_modules["fc1"] = new NN::Linear(m_context, d_model, intermediate_size);
                m_modules["fc2"] = new NN::Linear(m_context, intermediate_size, d_model);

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
                    x = ggml_gelu_inplace(m_context->GetRawContext(), x);
                }
                else {
                    x = ggml_gelu_quick_inplace(m_context->GetRawContext(), x);
                }
                x = fc2->Forward(x);
                return x;
            }
        };

        class CLIPLayer : public NN::Module {
        protected:
            int64_t d_model;  // hidden_size/embed_dim
            int64_t n_head;
            int64_t intermediate_size;

        public:
            CLIPLayer(NN::Context* ctx, int64_t d_model, int64_t n_head, int64_t intermediate_size, bool proj_in = false) : NN::Module{ ctx }, d_model(d_model), n_head(n_head), intermediate_size(intermediate_size) {
                m_modules["self_attn"] = new NN::MultiheadAttention(ctx, d_model, n_head, true, true, proj_in);

                m_modules["layer_norm1"] = new NN::LayerNorm(ctx, d_model);
                m_modules["layer_norm2"] = new NN::LayerNorm(ctx, d_model);

                m_modules["mlp"] = new CLIPMLP(ctx, d_model, intermediate_size);
            }

            struct ggml_tensor* Forward(struct ggml_tensor* x, bool mask = true) {
                // x: [N, n_token, d_model]
                auto self_attn = static_cast<NN::MultiheadAttention*>(m_modules["self_attn"]);
                auto layer_norm1 = static_cast<NN::LayerNorm*>(m_modules["layer_norm1"]);
                auto layer_norm2 = static_cast<NN::LayerNorm*>(m_modules["layer_norm2"]);
                auto mlp = static_cast<CLIPMLP*>(m_modules["mlp"]);

                x = ggml_add(m_context->GetRawContext(), x, self_attn->Forward(layer_norm1->Forward(x), mask));
                x = ggml_add(m_context->GetRawContext(), x, mlp->Forward(layer_norm2->Forward(x)));
                return x;
            }
        };

        class CLIPEncoder : public NN::Module {
        protected:
            int64_t n_layer;

        public:
            CLIPEncoder(NN::Context* ctx, int64_t n_layer, int64_t d_model, int64_t n_head, int64_t intermediate_size, bool proj_in = false) : NN::Module{ ctx }, n_layer(n_layer) {
                for (int i = 0; i < n_layer; i++) {
                    std::string name = "layers." + std::to_string(i);
                    m_modules[name] = new CLIPLayer(m_context, d_model, n_head, intermediate_size, proj_in);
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
            CLIPEmbeddings(NN::Context* ctx, uint32_t embed_dim, uint32_t vocab_size = 49408, uint32_t num_positions = 77) : NN::Module{ ctx }, embed_dim{ embed_dim }, vocab_size{ vocab_size }, num_positions{ num_positions } {

			}

            virtual void CreateParamTensors() override {
				m_params["token_embedding.weight"] = ggml_new_tensor_2d(m_context->GetRawContext(), m_context->GetPreferDType(), embed_dim, vocab_size);
				m_params["position_embedding.weight"] = ggml_new_tensor_2d(m_context->GetRawContext(), m_context->GetPreferDType(), embed_dim, num_positions);

                NN::Module::CreateParamTensors();
            }

			struct ggml_tensor* Forward(struct ggml_tensor* input_ids, struct ggml_tensor* custom_embed_weight = nullptr) {
				// input_ids: [N, n_token]
				ggml_tensor* token_embed_weight = m_params["token_embedding.weight"];
				ggml_tensor* position_embed_weight = m_params["position_embedding.weight"];
                ggml_context* ctx = m_context->GetRawContext();

				GGML_ASSERT(input_ids->ne[0] == position_embed_weight->ne[1]);
				input_ids = ggml_reshape_3d(ctx, input_ids, input_ids->ne[0], 1, input_ids->ne[1]);
				ggml_tensor* token_embedding = ggml_get_rows(ctx, custom_embed_weight != NULL ? custom_embed_weight : token_embed_weight, input_ids);
				token_embedding = ggml_reshape_3d(ctx, token_embedding, token_embedding->ne[0], token_embedding->ne[1], token_embedding->ne[3]);

				// token_embedding + position_embedding
				ggml_tensor* x = ggml_add(ctx, token_embedding, position_embed_weight);  // [N, n_token, embed_dim]
				return x;
			}
        protected:
            uint32_t embed_dim;
            uint32_t vocab_size;
            uint32_t num_positions;
		};

        class CLIPTextModel : public NN::Module {
        public:
            CLIPTextModel(NN::Context* ctx, int32_t hidden_size, int32_t intermediate_size, int32_t n_head, int32_t n_layer, bool proj_in = false, int32_t vocab_size = 49408, int32_t n_token = 77) : NN::Module{ ctx } {
                m_modules["transformer.text_model.embeddings"] = new CLIPEmbeddings(m_context, hidden_size, vocab_size, n_token);
                m_modules["transformer.text_model.encoder"] = new CLIPEncoder(m_context, n_layer, hidden_size, n_head, intermediate_size, proj_in);
            }

            struct ggml_tensor* Forward(struct ggml_tensor* input_ids, struct ggml_tensor* input_weights, int clip_skip = -1) {
                // input_ids: [N, n_token]
                auto embeddings = static_cast<CLIPEmbeddings*>(m_modules["transformer.text_model.embeddings"]);
                auto encoder = static_cast<CLIPEncoder*>(m_modules["transformer.text_model.encoder"]);

                auto x = embeddings->Forward(input_ids, nullptr);  // [N, n_token, hidden_size]
                auto batch = x->ne[0], n_token = x->ne[1];
                auto weights = ggml_repeat_4d(m_context->GetRawContext(), input_weights, batch, n_token, 1, 1);
                x = encoder->Forward(x, clip_skip, true);

                return x;  // [N, n_token, hidden_size]
            }

        protected:
            struct ggml_tensor* ggml_ext_linear(struct ggml_tensor* x, struct ggml_tensor* w, struct ggml_tensor* b, bool force_prec_f32 = false, float scale = 1.f) {
                ggml_context* ctx = m_context->GetRawContext();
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

        class OpenCLIPVitBIGG14TextModel : public CLIPTextModel {
        public:
            static constexpr int32_t hidden_size = 1280;
        public:
            OpenCLIPVitBIGG14TextModel(NN::Context* ctx, int32_t projection_dim = 1280, bool proj_in = false) : CLIPTextModel(ctx, hidden_size, 5120, 20, 32, proj_in), projection_dim{ projection_dim }, with_final_ln{ with_final_ln } {
                //m_modules["ln_final"] = new NN::LayerNorm(m_context, hidden_size);

                // model.positional_embedding
                // model.ln_final
                // model.text_projection
            }

            /*

            struct ggml_tensor* Forward(struct ggml_tensor* input_ids, struct ggml_tensor* tkn_embeddings = nullptr, size_t max_token_idx = 0, bool return_pooled = false, int clip_skip = -1) {
                // input_ids: [N, n_token]
                // transformer.text_model.embeddings => model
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
                    ggml_tensor* pooled = ggml_view_1d(m_context->GetRawContext(), x, hidden_size, x->nb[1] * max_token_idx);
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
            */
        protected:
            int32_t projection_dim;
            bool with_final_ln;
        };

        class OpenCLIPVitH14TextModel : public CLIPTextModel {
        public:
            OpenCLIPVitH14TextModel(NN::Context* ctx, bool proj_in = false): CLIPTextModel(ctx, 1024, 4096, 16, 24, proj_in) {

            }
        };

        class OpenAICLIPVitL14TextModel : public CLIPTextModel {
        private:
            static constexpr int32_t hidden_size = 768;
        public:
            OpenAICLIPVitL14TextModel(NN::Context* ctx, bool proj_in = false) : CLIPTextModel(ctx, hidden_size, 3072, 12, 12, proj_in) {
                m_modules["transformer.text_model.final_layer_norm"] = new NN::LayerNorm(m_context, hidden_size);
            }

            struct ggml_tensor* Forward(struct ggml_tensor* input_ids) {
                auto final_layer_norm = static_cast<NN::LayerNorm*>(m_modules["transformer.text_model.final_layer_norm"]);

                ggml_tensor* ret = CLIPTextModel::Forward(input_ids);
                ret = final_layer_norm->Forward(ret);
                return ret;
            }
        };


        class SD1xTextModel : public NN::Module {
        public:
            SD1xTextModel(NN::Context* ctx) : NN::Module{ ctx } {
                m_modules["cond_stage_model"] = new OpenAICLIPVitL14TextModel(ctx);
            }

            struct ggml_tensor* Forward(struct ggml_tensor* input_ids, struct ggml_tensor* tkn_embeddings = nullptr, size_t max_token_idx = 0, int clip_skip = -1) {
                auto model = static_cast<OpenAICLIPVitL14TextModel*>(m_modules["cond_stage_model"]);
                return model->Forward(input_ids, tkn_embeddings, max_token_idx, clip_skip);
            }
        };

        class SD2xTextModel : public NN::Module {
        public:
            SD2xTextModel(NN::Context* ctx) : NN::Module{ ctx } {
                m_modules["cond_stage_model"] = new OpenCLIPVitH14TextModel(ctx);
            }

            struct ggml_tensor* Forward(struct ggml_tensor* input_ids, struct ggml_tensor* tkn_embeddings = nullptr, size_t max_token_idx = 0, int clip_skip = -1) {
                auto model = static_cast<OpenAICLIPVitL14TextModel*>(m_modules["cond_stage_model"]);
                return model->Forward(input_ids, tkn_embeddings, max_token_idx, clip_skip);
            }
        };

        class SDXLGTextModel : public OpenCLIPVitBIGG14TextModel {
        public:
            SDXLGTextModel(NN::Context* ctx, int32_t projection_dim = 1280) : OpenCLIPVitBIGG14TextModel(ctx, projection_dim) {
                m_modules["ln_final"] = new NN::LayerNorm(m_context, hidden_size);
            }

            virtual void CreateParamTesnros() {
                m_params["text_projection"] = ggml_new_tensor_2d(m_context->GetRawContext(), m_context->GetPreferDType(), projection_dim, hidden_size);

                NN::Module::CreateParamTensors();
            }

            std::tuple<struct ggml_tensor*, struct ggml_tensor*> Forward(struct ggml_tensor* input_ids, ggml_tensor* input_weights, int clip_skip = -1) {
                ggml_tensor* model_result = OpenCLIPVitBIGG14TextModel::Forward(input_ids, input_weights, clip_skip); // [N, n_token, hidden_size]


            }
        };

        class SDXLTextModel : public NN::Module {
        public:
            SDXLTextModel(NN::Context* ctx) : NN::Module{ ctx } {
                m_modules["conditioner.embedders.0"] = new OpenAICLIPVitL14TextModel(m_context);
                auto text_encoder_2 = new OpenCLIPVitBIGG14TextModel(m_context);
                m_modules["conditioner.embedders.1"] = text_encoder_2;

                // extra modules for text_encoder 2
                m_modules["conditioner.embedders.1.ln_final"] = new NN::LayerNorm(m_context, text_encoder_2->hidden_size);
            }

            virtual void CreateParamTesnros() {
                m_params["conditioner.embedders.1.text_projection"] = ggml_new_tensor_2d(m_context->GetRawContext(), m_context->GetPreferDType(), projection_dim, hidden_size);

                NN::Module::CreateParamTensors();
            }

            struct ggml_tensor* Forward(struct ggml_tensor* input_ids, struct ggml_tensor* tkn_embeddings = nullptr, size_t max_token_idx = 0, int clip_skip = -1) {
                auto text_encoder = static_cast<OpenAICLIPVitL14TextModel*>(m_modules["conditioner.embedders.0"]);
                auto text_encoder_2 = static_cast<OpenCLIPVitBIGG14TextModel*>(m_modules["conditioner.embedders.1"]);
                

            }

            std::string FixNameIssuse(std::string oldName) {
                std::string prefix = "conditioner.embedders.1.";
                if (!oldName.compare(0, prefix.length(), prefix)) {
                    // replace .model.transformer.resblocks. to .transformer.text_model.encoder.layers.
                    // TODO: embed1 use q,k,v 3 tensors but embed2 use qkv 1tensors
                }
                return oldName;
            }
        };
	}
}