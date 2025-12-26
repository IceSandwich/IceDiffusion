#pragma once
#include <string>

namespace IceDiffusion {
	namespace Utils {
		struct String {
			static std::string ReplaceAll(const std::string& str, const std::string& old_str, const std::string& new_str);
		};
	}
}