#pragma once
#include "parser.h"
#include <string>
#include <vector>

namespace IceDiffusion {
	namespace Tokenizer {
		class CLIPTokenizer {
		public:
			typedef std::pair<int, float> WordIdPair;
		public:
			CLIPTokenizer(const std::string tokenizer_path);
			std::vector<WordIdPair> ConvertToWeightedWordId(const std::vector<TokenWeightPair> weightedText);
		};
	}
}