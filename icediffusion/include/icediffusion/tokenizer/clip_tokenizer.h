#pragma once
#include "prompt_parser.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <map>
#include <set>
#include <icediffusion/utils/weighted_pair.hpp>

namespace IceDiffusion {
	namespace Tokenizer {
		struct IWordIdProvider {
			virtual std::vector<Utils::WordIdWeightedPair> Fetch(const std::string name) = 0;
		};

		class CLIPTokenizer {
		public:
			CLIPTokenizer(const std::string& path);
			std::vector<int> Encode(const std::string& text);
			int GetBOSTokenID() const { return m_bos_token_id; }
			int GetEOSTokenID() const { return m_eos_token_id; }
			int GetPadTokenID() const { return m_pad_token_id; }

			static constexpr int EmptyToken = -1;
		private:
			void loadVocab(const std::string& filename);
			void loadSpecialTokens(const std::string& filename);
			// only support utf8 merges text
			void loadMerges(const std::string& filename);
			void generateByteUnicodePairs();

			std::u32string bpe(const std::u32string& token);
			static std::set<std::pair<std::u32string, std::u32string>> getPairs(const std::vector<std::u32string>& subwords);
		private:
			// ===== vocab =====
			std::unordered_map<std::string, int> m_vocab;

			// ===== BPE =====
			std::map<std::pair<std::u32string, std::u32string>, int> m_bpeRanks;
			std::unordered_map<int, std::u32string> m_byteEncoder;
			std::unordered_map<std::u32string, int> m_byteDecoder;
			std::unordered_map<int, std::u32string> m_decoder;
			std::unordered_map<std::u32string, int> m_encoder;
			int m_encoderLen, m_bpeLen;

			// ===== special token ids =====
			int m_bos_token_id = EmptyToken;
			int m_eos_token_id = EmptyToken;
			int m_pad_token_id = EmptyToken;
		};

		class CLIPTokenizerForSD {
		public:
			CLIPTokenizerForSD(const std::string& path);
			std::vector<std::vector<Utils::WordIdWeightedPair>> Encode(const std::vector<TokenWeightPair> tokens, uint32_t max_token = 77, IWordIdProvider* embeddingProvider = nullptr, std::vector<uint32_t>* reportLen = nullptr);
		private:
			std::vector<std::string> tokenSplit(const std::string& text);
			void packRow(std::vector<Utils::WordIdWeightedPair>& row, uint32_t max_token);
		private:
			CLIPTokenizer m_tokenizer;
			uint32_t m_consumeTokens;
			bool m_hasBOS;
			bool m_hasEOS;
		};
	}
}