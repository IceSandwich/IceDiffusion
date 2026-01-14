#pragma once
#include <vector>
#include <string>
#include <tuple>
#include <string_view>
#include <array>

namespace IceDiffusion {
	namespace Tokenizer {
		typedef std::pair<std::string, float> TokenWeightPair;

		struct PromptParserResult {
			std::vector<TokenWeightPair> loras;
			std::vector<TokenWeightPair> embeddings;
			std::vector<TokenWeightPair> prompts;
		};
		
		class PromptParser {
		public:
			static PromptParserResult Parse(std::string prompt);
		private:
			static std::vector<std::string> parseParentheses(const std::string& str);
			static std::vector<TokenWeightPair> tokenWeights(const std::string& str, const float current_weight = 1.0); // 需要先自行escape和unescape再传入
			static std::string escapeImportant(const std::string& str);
			static std::string unescapeImportant(const std::string& str);
		private:
			static constexpr std::array<char, 2> s_startMark{ '(', '[' };
			static constexpr std::array<char, 4> s_skipMergeMark{ '(', '[', '<', '\n' };
			static constexpr std::array<char, 2> s_endMark{ ')', ']' };
			static constexpr std::array<float, 2> s_multiplyMark{ 1.1f, 1.0f / 1.1f };
		};
	}
}