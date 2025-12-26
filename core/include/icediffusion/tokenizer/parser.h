#pragma once
#include <vector>
#include <string>
#include <string_view>

namespace IceDiffusion {
	namespace Tokenizer {
		typedef std::pair<std::string_view, float> TokenWeightPair;

        std::vector<std::string_view> ParseParentheses(const std::string_view str);

		// 需要先自行escape和unescape
        std::vector<TokenWeightPair> TokenWeights(const std::string_view str, const float current_weight = 1.0);

		std::string EscapeImportant(const std::string& str);
		std::string UnescapeImportant(const std::string_view str);
	}
}