#include <icediffusion/tokenizer/prompt_parser.h>
#include <icediffusion/utils/string.h>
#include <spdlog/spdlog.h>
#include <string>
#include <regex>

namespace IceDiffusion::Tokenizer {

    /*
    std::u32string bpe(const std::u32string& token) {
        std::vector<std::u32string> word;

        for (int i = 0; i < token.size() - 1; i++) {
            word.emplace_back(1, token[i]);
        }
        word.push_back(token.substr(token.size() - 1) + utf8_to_utf32("</w>"));

        std::set<std::pair<std::u32string, std::u32string>> pairs = get_pairs(word);

        if (pairs.empty()) {
            return token + utf8_to_utf32("</w>");
        }

        while (true) {
            auto min_pair_iter = std::min_element(pairs.begin(),
                pairs.end(),
                [&](const std::pair<std::u32string, std::u32string>& a,
                    const std::pair<std::u32string, std::u32string>& b) {
                        if (bpe_ranks.find(a) == bpe_ranks.end()) {
                            return false;
                        }
                        else if (bpe_ranks.find(b) == bpe_ranks.end()) {
                            return true;
                        }
                        return bpe_ranks.at(a) < bpe_ranks.at(b);
                });

            const std::pair<std::u32string, std::u32string>& bigram = *min_pair_iter;

            if (bpe_ranks.find(bigram) == bpe_ranks.end()) {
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
            pairs = get_pairs(word);
        }

        std::u32string result;
        for (int i = 0; i < word.size(); i++) {
            result += word[i];
            if (i != word.size() - 1) {
                result += utf8_to_utf32(" ");
            }
        }

        return result;
    }*/

    PromptParserResult PromptParser::Parse(std::string prompt) const {
        prompt.erase(std::remove(prompt.begin(), prompt.end(), '\r'), prompt.end());
        prompt = escapeImportant(prompt);

        PromptParserResult result;
        for (auto& item : tokenWeights(prompt)) {
            item.first = unescapeImportant(item.first);

            if (Utils::String::StartsWith(item.first, "<lora:")) {
                result.loras.emplace_back(item);
                continue;
            }

            if (Utils::String::StartsWith(item.first, "<embedding:")) {
                result.embeddings.emplace_back(item);
                result.prompts.emplace_back(item);
                continue;
            }

            if (item.first.front() == '<') {
                spdlog::error("Unknown mark prompt: {}.", item.first);
            }

            // 合并同权重的但不是特殊符号开头的
            if constexpr (const bool mergePrompts = true; mergePrompts) {
                if (result.prompts.size() > 0 && std::abs(result.prompts.back().second - item.second) < 1e-5 && std::find(s_skipMergeMark.cbegin(), s_skipMergeMark.cend(), result.prompts.back().first.front()) == s_skipMergeMark.cend() && std::find(s_skipMergeMark.cbegin(), s_skipMergeMark.cend(), item.first.front()) == s_skipMergeMark.cend()) {
                    result.prompts.back().first += item.first;
                }
                else {
                    result.prompts.emplace_back(item);
                }
            }
            else {
                result.prompts.emplace_back(item);
            }

        }
        return result;
    }

    std::vector<std::string> PromptParser::parseParentheses(const std::string& str) {
        std::vector<std::string> result;

        size_t current_start = 0;
        size_t current_len = 0;
        int nesting_level = 0;

        for (size_t i = 0; i < str.size(); ++i) {
            char c = str[i];

            switch (c) {
            case '(':
            case '[':
            case '<':
            {
                if (nesting_level == 0) {
                    if (current_len > 0) {
                        result.emplace_back(str.substr(current_start, current_len));
                    }
                    current_start = i;
                    current_len = 1;
                }
                else {
                    ++current_len;
                }
                ++nesting_level;
            }
            break;
            case ')':
            case ']':
            case '>':
            {
                --nesting_level;
                ++current_len;
                if (nesting_level == 0) {
                    result.emplace_back(str.substr(current_start, current_len));
                    current_len = 0;
                }
            }
            break;
            case '\n':
            {
                if (nesting_level == 0) {
                    if (current_len > 0) {
                        result.emplace_back(str.substr(current_start, current_len));
                        result.emplace_back("\n");
                    }
                    current_len = 0;
                }
                else {
                    ++current_len;
                }
            }
            break;
            default: {
                if (current_len == 0) {
                    current_start = i;
                }
                ++current_len;
            }
            }
        }

        if (current_len > 0) {
            result.emplace_back(str.substr(current_start, current_len));
        }

        return result;
    }

    std::vector<TokenWeightPair> PromptParser::tokenWeights(const std::string& str, const float current_weight) {
        auto parts = parseParentheses(str);
        std::vector<TokenWeightPair> out;

        for (auto x : parts) {
            float weight = current_weight;
            decltype(s_startMark)::const_iterator startWithBracket;
            std::size_t atPos;

            if (x.size() >= 2 && (startWithBracket = std::find(s_startMark.cbegin(), s_startMark.cend(), x.front())) != s_startMark.end() && x.back() == s_endMark[(atPos = std::distance(s_startMark.cbegin(), startWithBracket))]) {
                // 去掉外层括号
                x = x.substr(1, x.size() - 2);

                float weight_multiply = s_multiplyMark[atPos];

                auto pos = x.rfind(':');
                if (pos != std::string::npos && pos > 0) {
                    std::string weight_str = x.substr(pos + 1);
                    std::size_t idx;
                    try {
                        float new_weight = std::stof(weight_str, &idx);
                        if (idx != weight_str.size()) {
                            throw std::exception("cannot convert to float");
                        }
                        x = x.substr(0, pos);
                        weight_multiply = new_weight;
                    }
                    catch (...) {
                        spdlog::error("[IceDiffusion.Parser] Cannot parse weight: `{}`.", weight_str);
                    }
                }

                weight *= weight_multiply;
                auto sub = tokenWeights(x, weight);
                out.insert(out.end(), sub.begin(), sub.end());
            }
            else {
                out.emplace_back(x, current_weight);
            }
        }

        return out;
    }

    std::string PromptParser::escapeImportant(const std::string& str) {
        std::string ret = str;
        ret = Utils::String::ReplaceAll(ret, "\\)", "\1\2");
        ret = Utils::String::ReplaceAll(ret, "\\(", "\1\3");
        return ret;
    }

    std::string PromptParser::unescapeImportant(const std::string& str) {
        std::string ret{ str };
        ret = Utils::String::ReplaceAll(ret, "\1\2", ")");
        ret = Utils::String::ReplaceAll(ret, "\1\3", "(");
        return ret;
    }

}