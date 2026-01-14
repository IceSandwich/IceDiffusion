import abc
import typing

class ITokenizer(abc.ABC):
	@abc.abstractmethod
	def Tokenize(self, weightd_prompts: typing.List[typing.List[typing.Tuple[str, float]]]) -> typing.Tuple[typing.List[int], typing.List[float]]:
		raise NotImplementedError()