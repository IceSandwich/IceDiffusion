import typing
from .interfaces import ITokenizer
import transformers

class LanguageTokenizer(ITokenizer):
	def __init__(self):
		transformers.AutoTokenizer()