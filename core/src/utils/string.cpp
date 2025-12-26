#include <icediffusion/utils/string.h>

namespace IceDiffusion::Utils {
	std::string String::ReplaceAll(const std::string& str, const std::string& old_str, const std::string& new_str) {
		std::string out = str;
		for (std::size_t pos = 0; (pos = out.find(old_str, pos)) != std::string::npos; pos += new_str.length()) {
			out.replace(pos, old_str.length(), new_str);
		}
		return out;
	}
}