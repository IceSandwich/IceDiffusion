#include <icediffusion/tokenizer/parser.h>
#include <icediffusion/utils/string.h>
#include <string>

namespace IceDiffusion::Tokenizer {
    std::vector<std::string_view> ParseParentheses(const std::string_view str) {
        std::vector<std::string_view> result;

        size_t current_start = 0;
        size_t current_len = 0;
        int nesting_level = 0;
        bool escape = false;

        for (size_t i = 0; i < str.size(); ++i) {
            char c = str[i];

            if (c == '(') {
                if (nesting_level == 0) {
                    if (current_len > 0) {
                        result.emplace_back(str.substr(current_start, current_len));
                    }
                    current_start = i;
                    current_len = 1;
                } else {
                    ++current_len;
                }
                ++nesting_level;
            } else if (c == ')') {
                --nesting_level;
                ++current_len;
                if (nesting_level == 0) {
                    result.emplace_back(str.substr(current_start, current_len));
                    current_len = 0;
                }
            } else {
                if (current_len == 0) {
                    current_start = i;
                }
                ++current_len;
            }
        }

        if (current_len > 0) {
            result.emplace_back(str.substr(current_start, current_len));
        }

        return result;
    }

    std::vector<TokenWeightPair> TokenWeights(const std::string_view str, const float current_weight) {
        auto parts = ParseParentheses(str);
        std::vector<TokenWeightPair> out;

        for (auto x : parts) {
            float weight = current_weight;

            if (x.size() >= 2 && x.front() == '(' && x.back() == ')') {
                // È¥µôÍâ²ãÀ¨ºÅ
                x = x.substr(1, x.size() - 2);

                weight *= 1.1;

                auto pos = x.rfind(':');
                if (pos != std::string_view::npos && pos > 0) {
                    try {
                        weight = std::stod(std::string(x.substr(pos + 1)));
                        x = x.substr(0, pos);
                    } catch (...) {
                        // ºöÂÔ½âÎöÊ§°Ü
                    }
                }

                auto sub = TokenWeights(x, weight);
                out.insert(out.end(), sub.begin(), sub.end());
            } else {
                out.emplace_back(x, current_weight);
            }
        }

        return out;
    }

    std::string EscapeImportant(const std::string& str) {
        std::string ret = str;
        ret = Utils::String::ReplaceAll(ret, "\\)", "\1\2");
        ret = Utils::String::ReplaceAll(ret, "\\(", "\1\3");
        return ret;
    }

    std::string UnescapeImportant(const std::string_view str) {
        std::string ret{ str };
        ret = Utils::String::ReplaceAll(ret, "\1\2", ")");
        ret = Utils::String::ReplaceAll(ret, "\1\3", "(");
        return ret;
    }
}