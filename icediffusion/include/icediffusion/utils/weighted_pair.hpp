#pragma once
#include <vector>
#include <tuple>

namespace IceDiffusion {
	namespace Utils {
		typedef std::pair<int, float> WordIdWeightedPair;

		static std::tuple<std::vector<int>, std::vector<float>> SeparateWordIdWeightedPair(const std::vector<std::vector<WordIdWeightedPair>>& data) {
			std::size_t total_size = 0;
			for (const auto& item : data) {
				total_size += item.size();
			}

			std::tuple<std::vector<int>, std::vector<float>> ret;
			std::get<0>(ret).reserve(total_size);
			std::get<1>(ret).reserve(total_size);
			for (const auto& pitem : data) {
				for (const auto& sitem : pitem) {
					std::get<0>(ret).push_back(sitem.first);
					std::get<1>(ret).push_back(sitem.second);
				}
			}

			return ret;
		}
	}
}