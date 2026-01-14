#include <icediffusion/engine/context.h>
#include <ggml.h>

namespace IceDiffusion::Engine {
	Context::Context() {
		std::size_t buf_size = ggml_tensor_overhead() * GGML_DEFAULT_GRAPH_SIZE + ggml_graph_overhead();
		m_buf.resize(buf_size);

		ggml_init_params params{
			buf_size,
			m_buf.data(),
			true
		};

		m_context = ggml_init(params);
	}


}