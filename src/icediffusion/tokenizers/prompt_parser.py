import typing
import dataclasses

@dataclasses.dataclass
class PromptParserResult:
	WeightedPrompts: typing.List[typing.List[typing.Tuple[str, float]]]
	Loras: typing.List[typing.Tuple[str, float]]
	Embeddings: typing.List[typing.Tuple[str, float]]

	def __init__(self):
		super().__init__()
		self.WeightedPrompts = []
		self.Loras = []
		self.Embeddings = []

class PromptParser:
	@classmethod
	def Parse(cls, prompt: str) -> PromptParserResult:
		ret = PromptParserResult()
		text = cls.escape_important(prompt)
		parsed_weights = cls.token_weights(text, 1.0)
		for weighted_segment, weight in parsed_weights:
			to_tokenize = cls.unescape_important(weighted_segment)
			if len(ret.WeightedPrompts) == 0:
				ret.WeightedPrompts.append([])
			ret.WeightedPrompts[0].append((to_tokenize, weight))
		return ret

	@classmethod
	def parse_parentheses(cls, string: str) -> typing.List[str]:
		result: typing.List[str] = []
		current_item = ""
		nesting_level = 0
		for char in string:
			if char == "(":
				if nesting_level == 0:
					if current_item:
						result.append(current_item)
						current_item = "("
					else:
						current_item = "("
				else:
					current_item += char
				nesting_level += 1
			elif char == ")":
				nesting_level -= 1
				if nesting_level == 0:
					result.append(current_item + ")")
					current_item = ""
				else:
					current_item += char
			else:
				current_item += char
		if current_item:
			result.append(current_item)
		return result

	@classmethod
	def token_weights(cls, string: str, current_weight: float) -> typing.List[typing.Tuple[str, float]]:
		a = cls.parse_parentheses(string)
		out: typing.List[typing.Tuple[str, float]] = []
		for x in a:
			weight = current_weight
			if len(x) >= 2 and x[-1] == ')' and x[0] == '(':
				x = x[1:-1]
				xx = x.rfind(":")
				weight *= 1.1
				if xx > 0:
					try:
						weight = float(x[xx+1:])
						x = x[:xx]
					except:
						pass
				out += cls.token_weights(x, weight)
			else:
				out += [(x, current_weight)]
		return out
	
	@classmethod
	def escape_important(cls, text: str):
		text = text.replace("\\)", "\0\1")
		text = text.replace("\\(", "\0\2")
		return text

	@classmethod
	def unescape_important(cls, text: str):
		text = text.replace("\0\1", ")")
		text = text.replace("\0\2", "(")
		return text
	
if __name__ == "__main__":
	output = PromptParser.token_weights("<lora:xxx>hi, fuck, (highlight), goodbye", 1.0)
	print(output)