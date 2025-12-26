#include <iostream>
#include <icediffusion/filesystem/safetensors.h>
#include <icediffusion/tokenizer/parser.h>

int main() {
	std::cout << "hello world" << std::endl;

	std::string str = "(ab)cd, (t\\(tf), withok(o,r\\)2:1.8)d, koq(ml)";
	str = IceDiffusion::Tokenizer::EscapeImportant(str);
	auto res = IceDiffusion::Tokenizer::TokenWeights(str);
	for (const auto& item : res) {
		std::cout << '\"' << IceDiffusion::Tokenizer::UnescapeImportant(item.first) << "\"\t" << item.second << std::endl;
	}

	return 0;
}