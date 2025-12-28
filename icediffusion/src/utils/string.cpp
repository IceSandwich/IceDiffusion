#include <icediffusion/utils/string.h>
#include <regex>
#include <codecvt>

namespace IceDiffusion::Utils {
	std::string String::ReplaceAll(std::string str, const std::string& old_str, const std::string& new_str) {
		for (std::size_t pos = 0; (pos = str.find(old_str, pos)) != std::string::npos; pos += new_str.length()) {
			str.replace(pos, old_str.length(), new_str);
		}
		return str;
	}

	std::string String::CleanWhiteSpace(std::string text) {
		text = std::regex_replace(text, std::regex(R"(\s+)"), " ");
		text = Strip(text);
		return text;
	}

	std::string String::Strip(const std::string& str) {
		std::string::size_type start = str.find_first_not_of(" \t\n\r\v\f");
		std::string::size_type end = str.find_last_not_of(" \t\n\r\v\f");

		if (start == std::string::npos) {
			// String contains only whitespace characters
			return "";
		}

		return str.substr(start, end - start + 1);
	}

	std::u32string String::ConvertUnicodeValueToUTF32(int unicode_value) {
		std::u32string utf32_string = { static_cast<char32_t>(unicode_value) };
		return utf32_string;
	}

	bool String::StartsWith(const std::string& str, const std::string& prefix) {
		if (prefix.length() > str.length()) return false;
		return str.compare(0, prefix.length(), prefix) == 0;
	}

	void String::ToLower(std::string& text) {
		std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
	}

	std::u32string String::UTF8ToUTF32(const std::string& utf8_str) {
		std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> converter;
		return converter.from_bytes(utf8_str);
	}

	std::string String::UTF32ToUTF8(const std::u32string& utf32_str) {
		std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> converter;
		return converter.to_bytes(utf32_str);
	}
}