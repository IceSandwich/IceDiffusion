#pragma once
#include <vector>

namespace IceDiffusion {
	namespace Engine {
		class Context {
		public:
			Context();
			void* GetData() const { return m_context; }
		private:
			std::vector<uint8_t> m_buf;
			void* m_context = nullptr;
		};

		
	}
}