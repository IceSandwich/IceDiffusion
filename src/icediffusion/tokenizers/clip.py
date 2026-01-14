import typing, os
import transformers
from .interfaces import ITokenizer

class CLIPTokenizer(ITokenizer):
	def __init__(self):
		tokenizer_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "assets", "sd1_tokenizer")
		self.tokenizer: transformers.CLIPTokenizer = transformers.CLIPTokenizer.from_pretrained(tokenizer_path)
		self.max_length = 77

		empty = self.tokenizer('')["input_ids"]
		self.start_token = empty[0]
		self.token_start = 1
		self.end_token = empty[1]
		self.token_end = -1
		self.pad_token = empty[1]

	def SetMaxLength(self, max_length: int):
		self.max_length = max_length

	def Tokenize(self, weightd_prompts):
		tokens: typing.List[int] = []
		weights: typing.List[float] = []

		current_line_tokens: typing.List[int] = []
		current_line_weights: typing.List[float] = []
		current_line_max_length = self.max_length - 2
		def pack_current_line():
			nonlocal current_line_tokens
			nonlocal current_line_weights
			if len(current_line_tokens) <= 0: return
			remaining_length = current_line_max_length - len(current_line_tokens)
			current_line_tokens = [ self.start_token ] + current_line_tokens + [ self.pad_token ] * remaining_length + [ self.end_token ]
			current_line_weights = [ 1.0 ] + current_line_weights + [ 1.0 ] * remaining_length + [ 1.0 ]
			tokens.extend(current_line_tokens)
			weights.extend(current_line_weights)
			current_line_tokens.clear()
			current_line_weights.clear()

		for line in weightd_prompts:
			for weighted_segment, weight in line:
				ids: typing.List[int] = self.tokenizer(weighted_segment)["input_ids"][self.token_start:self.token_end]
				if len(current_line_tokens) + len(ids) > current_line_max_length:
					pack_current_line()
				current_line_tokens.extend(ids)
				current_line_weights.extend([ weight] * len(ids))
			pack_current_line()
		pack_current_line()

		return tokens, weights

if __name__ == "__main__":
	from .prompt_parser import PromptParser
	parse = PromptParser.Parse("solo, 1boy, (male), focus")
	tokenizer = CLIPTokenizer()
	print(parse.WeightedPrompts)
	t = tokenizer.Tokenize(parse.WeightedPrompts)
	print(len(t[0]))
	print(t)