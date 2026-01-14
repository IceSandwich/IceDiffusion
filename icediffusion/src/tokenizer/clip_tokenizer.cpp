#include <icediffusion/tokenizer/clip_tokenizer.h>
#include <icediffusion/utils/string.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <fstream>
#include <set>
#include <regex>
#include <filesystem>

namespace IceDiffusion::Tokenizer {
    static std::vector<std::pair<int, std::u32string>> s_byteUnicodePairs;

	CLIPTokenizer::CLIPTokenizer(const std::string& path) {
        std::filesystem::path p{ path };
        std::filesystem::path vocabFilename = p / "vocab.json";
        std::filesystem::path specialTokensMapFilename = p / "special_tokens_map.json";
        std::filesystem::path mergesFilename = p / "merges.txt";

        if (s_byteUnicodePairs.size() == 0) {
            generateByteUnicodePairs();
        }

        loadVocab(vocabFilename.string());
        loadSpecialTokens(specialTokensMapFilename.string());
        loadMerges(mergesFilename.string());
	}

    std::vector<int> CLIPTokenizer::Encode(const std::string& text) {
        std::string txt = Utils::String::CleanWhiteSpace(text);
        Utils::String::ToLower(txt);
        std::vector<int32_t> bpe_tokens;
        std::vector<std::string> token_strs;

        std::string token_str = text;
        std::u32string utf32_token;

        for (int i = 0; i < token_str.length(); i++) {
            unsigned char b = token_str[i];
            utf32_token += m_byteEncoder[b];
        }
        auto bpe_strs = bpe(utf32_token);
        size_t start = 0;
        size_t pos;
        while ((pos = bpe_strs.find(' ', start)) != std::u32string::npos) {
            auto bpe_str = bpe_strs.substr(start, pos - start);
            bpe_tokens.push_back(m_encoder[bpe_str]);
            token_strs.push_back(Utils::String::UTF32ToUTF8(bpe_str));

            start = pos + 1;
        }
        auto bpe_str = bpe_strs.substr(start, bpe_strs.size() - start);
        bpe_tokens.push_back(m_encoder[bpe_str]);
        token_strs.push_back(Utils::String::UTF32ToUTF8(bpe_str));

        return bpe_tokens;
    }

	void CLIPTokenizer::loadVocab(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open vocab file");
        }

        nlohmann::json j;
        file >> j;

        for (auto it = j.begin(); it != j.end(); ++it) {
            m_vocab[it.key()] = it.value().get<int>();
        }
	}

    void CLIPTokenizer::loadSpecialTokens(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open special_tokens_map.json");
        }

        nlohmann::json j;
        file >> j;

        auto get_id = [&](const std::string& token_name) -> int {
            if (!j.contains(token_name))
                return -1;

            std::string content;

            if (auto val = j[token_name]; val.is_string()) {
                content = val.get<std::string>();
            }
            else {
                content = val["content"];
            }

            auto it = m_vocab.find(content);
            if (it == m_vocab.end()) {
                throw std::runtime_error("Special token not found in vocab: " + content);
            }
            return it->second;
        };

        m_bos_token_id = get_id("bos_token");
        m_eos_token_id = get_id("eos_token");
        m_pad_token_id= get_id("pad_token");
    }

    void CLIPTokenizer::loadMerges(const std::string& filename) {
        std::ifstream inputFile(filename, std::ios::binary);
        if (!inputFile)
            throw std::runtime_error("Failed to open merges.txt");

        std::string utf8Content((std::istreambuf_iterator<char>(inputFile)), std::istreambuf_iterator<char>());
        utf8Content.erase(std::remove(utf8Content.begin(), utf8Content.end(), '\r'), utf8Content.end());
        inputFile.close();

        // printf("byte_unicode_pairs have %lu pairs \n", byte_unicode_pairs.size());
        //m_byteEncoder = std::unordered_map<int, std::u32string>(s_byteUnicodePairs.begin(), s_byteUnicodePairs.end());
        for (const auto& item : s_byteUnicodePairs) {
            m_byteEncoder[item.first] = item.second;
        }
        for (auto& pair : s_byteUnicodePairs) {
            m_byteDecoder[pair.second] = pair.first;
        }
        // for (auto & pair: byte_unicode_pairs) {
        //     std::cout << pair.first << ": " << pair.second << std::endl;
        // }
        std::vector<std::u32string> merges;
        size_t start = 0;
        size_t pos;
        std::u32string merges_utf32_str = Utils::String::UTF8ToUTF32(utf8Content);
        while ((pos = merges_utf32_str.find('\n', start)) != std::string::npos) {
            merges.push_back(merges_utf32_str.substr(start, pos - start));
            start = pos + 1;
        }
        // LOG_DEBUG("merges size %llu", merges.size());
        assert(merges.size() == 48895);
        merges = std::vector<std::u32string>(merges.begin() + 1, merges.end());
        std::vector<std::pair<std::u32string, std::u32string>> merge_pairs;
        for (const auto& merge : merges) {
            size_t space_pos = merge.find(' ');
            merge_pairs.emplace_back(merge.substr(0, space_pos), merge.substr(space_pos + 1));
            // LOG_DEBUG("%s", utf32_to_utf8(merge.substr(space_pos + 1)).c_str());
            // printf("%s :: %s | %s \n", utf32_to_utf8(merge).c_str(), utf32_to_utf8(merge.substr(0, space_pos)).c_str(),
            //                     utf32_to_utf8(merge.substr(space_pos + 1)).c_str());
        }
        std::vector<std::u32string> vocab;
        for (const auto& pair : s_byteUnicodePairs) {
            vocab.push_back(pair.second);
        }
        for (const auto& pair : s_byteUnicodePairs) {
            vocab.push_back(pair.second + Utils::String::UTF8ToUTF32("</w>"));
        }
        for (const auto& merge : merge_pairs) {
            vocab.push_back(merge.first + merge.second);
        }
        vocab.push_back(Utils::String::UTF8ToUTF32("<|startoftext|>"));
        vocab.push_back(Utils::String::UTF8ToUTF32("<|endoftext|>"));
        //LOG_DEBUG("vocab size: %llu", vocab.size());
        int i = 0;
        for (const auto& token : vocab) {
            m_encoder[token] = i;
            m_decoder[i] = token;
            i++;
        }
        m_encoderLen = i;

        //auto it = encoder.find(Utils::String::UTF8ToUTF32("img</w>"));
        //if (it != encoder.end()) {
        //    LOG_DEBUG("trigger word img already in vocab");
        //}
        //else {
        //    LOG_DEBUG("trigger word img not in vocab yet");
        //}

        int rank = 0;
        for (const auto& merge : merge_pairs) {
            m_bpeRanks[merge] = rank++;
        }
        m_bpeLen = rank;
    }

    void CLIPTokenizer::generateByteUnicodePairs() {
        std::set<int> byte_set;
        for (int b = static_cast<int>('!'); b <= static_cast<int>('~'); ++b) {
            byte_set.insert(b);
            s_byteUnicodePairs.push_back(std::pair<int, std::u32string>(b, Utils::String::ConvertUnicodeValueToUTF32(b)));
        }
        for (int b = 161; b <= 172; ++b) {
            byte_set.insert(b);
            s_byteUnicodePairs.push_back(std::pair<int, std::u32string>(b, Utils::String::ConvertUnicodeValueToUTF32(b)));
        }
        for (int b = 174; b <= 255; ++b) {
            byte_set.insert(b);
            s_byteUnicodePairs.push_back(std::pair<int, std::u32string>(b, Utils::String::ConvertUnicodeValueToUTF32(b)));
        }
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (byte_set.find(b) == byte_set.end()) {
                s_byteUnicodePairs.push_back(std::pair<int, std::u32string>(b, Utils::String::ConvertUnicodeValueToUTF32(n + 256)));
                ++n;
            }
        }
    }

    std::u32string CLIPTokenizer::bpe(const std::u32string& token) {
        std::vector<std::u32string> word;

        for (int i = 0; i < token.size() - 1; i++) {
            word.emplace_back(1, token[i]);
        }
        word.push_back(token.substr(token.size() - 1) + Utils::String::UTF8ToUTF32("</w>"));

        std::set<std::pair<std::u32string, std::u32string>> pairs = getPairs(word);

        if (pairs.empty()) {
            return token + Utils::String::UTF8ToUTF32("</w>");
        }

        while (true) {
            auto min_pair_iter = std::min_element(pairs.begin(),
                pairs.end(),
                [&](const std::pair<std::u32string, std::u32string>& a,
                    const std::pair<std::u32string, std::u32string>& b) {
                        if (m_bpeRanks.find(a) == m_bpeRanks.end()) {
                            return false;
                        }
                        else if (m_bpeRanks.find(b) == m_bpeRanks.end()) {
                            return true;
                        }
                        return m_bpeRanks.at(a) < m_bpeRanks.at(b);
                });

            const std::pair<std::u32string, std::u32string>& bigram = *min_pair_iter;

            if (m_bpeRanks.find(bigram) == m_bpeRanks.end()) {
                break;
            }

            std::u32string first = bigram.first;
            std::u32string second = bigram.second;
            std::vector<std::u32string> new_word;
            int32_t i = 0;

            while (i < word.size()) {
                auto it = std::find(word.begin() + i, word.end(), first);
                if (it == word.end()) {
                    new_word.insert(new_word.end(), word.begin() + i, word.end());
                    break;
                }
                new_word.insert(new_word.end(), word.begin() + i, it);
                i = static_cast<int32_t>(std::distance(word.begin(), it));

                if (word[i] == first && i < static_cast<int32_t>(word.size()) - 1 && word[i + 1] == second) {
                    new_word.push_back(first + second);
                    i += 2;
                }
                else {
                    new_word.push_back(word[i]);
                    i += 1;
                }
            }

            word = new_word;

            if (word.size() == 1) {
                break;
            }
            pairs = getPairs(word);
        }

        std::u32string result;
        for (int i = 0; i < word.size(); i++) {
            result += word[i];
            if (i != word.size() - 1) {
                result += Utils::String::UTF8ToUTF32(" ");
            }
        }

        return result;
    }

    std::set<std::pair<std::u32string, std::u32string>> CLIPTokenizer::getPairs(const std::vector<std::u32string>& subwords) {
        std::set<std::pair<std::u32string, std::u32string>> pairs;
        if (subwords.size() == 0) {
            return pairs;
        }
        std::u32string prev_subword = subwords[0];
        for (int i = 1; i < subwords.size(); i++) {
            std::u32string subword = subwords[i];
            std::pair<std::u32string, std::u32string> pair(prev_subword, subword);
            pairs.insert(pair);
            prev_subword = subword;
        }
        return pairs;
    }


    CLIPTokenizerForSD::CLIPTokenizerForSD(const std::string& path) : m_tokenizer{ path } {
        m_hasBOS = m_tokenizer.GetBOSTokenID() != CLIPTokenizer::EmptyToken;
        m_hasEOS = m_tokenizer.GetEOSTokenID() != CLIPTokenizer::EmptyToken;
        m_consumeTokens = static_cast<uint32_t>(m_hasBOS) + static_cast<uint32_t>(m_hasEOS);
    }

    std::vector<std::string> CLIPTokenizerForSD::tokenSplit(const std::string& text) {
        std::regex pat(R"('s|'t|'re|'ve|'m|'ll|'d|[[:alpha:]]+|[[:digit:]]|[^[:space:][:alpha:][:digit:]]+)",
            std::regex::icase);
        std::sregex_iterator iter(text.begin(), text.end(), pat);
        std::sregex_iterator end;

        std::vector<std::string> result;
        for (; iter != end; ++iter) {
            result.emplace_back(iter->str());
        }

        return result;
    }


    std::vector<std::vector<Utils::WordIdWeightedPair>> CLIPTokenizerForSD::Encode(const std::vector<TokenWeightPair> tokens, uint32_t max_token, IWordIdProvider* embeddingProvider, std::vector<uint32_t>* reportLen) {
        std::vector<std::vector<Utils::WordIdWeightedPair>> ret;
        std::vector<Utils::WordIdWeightedPair> row;
        std::vector<int> encoded;
        std::vector<std::string> splited;
        row.reserve(max_token);

        uint32_t maxSeats = max_token - m_consumeTokens;
        if (reportLen) {
            reportLen->clear();
        }

        for (const auto& token : tokens) {
            if (!token.first.compare("\n")) {
                if (row.size() > 0) {
                    reportLen->push_back(row.size() + m_consumeTokens); // 未加pad token但是已经加了bos、eos的长度
                    packRow(row, max_token);
                    ret.push_back(row);
                    row.clear();
                }
                continue;
            }

            if (token.first.front() == '<') {
                spdlog::info("skip {}", token.first);
                continue;
            }

            splited = tokenSplit(token.first);
            auto transf = [weight = token.second](const int id) {
                return std::make_pair(id, weight);
            };
            for (const auto& splitedToken : splited) {
                encoded = m_tokenizer.Encode(splitedToken);
                assert(encoded.size() <= maxSeats);

                if (row.size() + encoded.size() > maxSeats) {
                    reportLen->push_back(row.size() + m_consumeTokens);
                    packRow(row, max_token);
                    ret.push_back(row);
                    row.clear();
                    row.resize(encoded.size());
                    std::transform(encoded.cbegin(), encoded.cend(), row.begin(), transf);
                }
                else {
                    std::size_t oldSize = row.size();
                    row.resize(oldSize + encoded.size());
                    std::transform(encoded.cbegin(), encoded.cend(), row.begin() + oldSize, transf);
                }
            }
        }

        if (row.size() > 0) {
            if (reportLen) {
                reportLen->push_back(row.size() + m_consumeTokens);
            }
            packRow(row, max_token);
            ret.push_back(row);
        }

        return ret;
    }

    void CLIPTokenizerForSD::packRow(std::vector<Utils::WordIdWeightedPair>& row, uint32_t max_token) {
        uint32_t maxSeats = max_token - m_consumeTokens; // 75

        if (row.size() >= maxSeats) {
            spdlog::error("Row size out of capacity {}: {}", maxSeats, row.size());
            return;
        }

        std::size_t currentSize = row.size();
        row.resize(maxSeats);
        std::fill(row.begin() + currentSize, row.end(), std::make_pair(m_tokenizer.GetPadTokenID(), 1.0f));

        if (m_hasBOS) {
            row.insert(row.begin(), std::make_pair(m_tokenizer.GetBOSTokenID(), 1.0f));
        }

        if (m_hasEOS) {
            row.insert(row.end(), std::make_pair(m_tokenizer.GetEOSTokenID(), 1.0f));
        }
    }
}