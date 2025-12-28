#pragma once
#include <string>

namespace IceDiffusion {
	namespace Utils {
		struct String {
			static std::string ReplaceAll(std::string str, const std::string& old_str, const std::string& new_str);
			static std::string CleanWhiteSpace(std::string str);
			static std::string Strip(const std::string& str);
			static std::u32string ConvertUnicodeValueToUTF32(int unicode_value);
			static bool StartsWith(const std::string& str, const std::string& prefix);
			static void ToLower(std::string& str);
			static std::u32string UTF8ToUTF32(const std::string& utf8_str);
			static std::string UTF32ToUTF8(const std::u32string& utf32_str);
		};
	}
}