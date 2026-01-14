#pragma once
#include <string>

namespace IceDiffusion {
	namespace Utils {
        struct MemInfo {
            std::size_t FreeMem;
            std::size_t TotalMem;
            std::string Error;

            operator bool() const {
                return Error.empty();
            }
        };

		class System {
            MemInfo GetCudaMemInfo();

            MemInfo GetSystemMemInfo();
		};
	}
}