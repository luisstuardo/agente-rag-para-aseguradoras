from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from pydantic import PrivateAttr
from tiktoken import Encoding, get_encoding


class OpenAITokenizer(BaseTokenizer):
    """Adapt tiktoken to Docling's token counting interface."""

    max_length: int = 512
    _encoding: Encoding = PrivateAttr()

    def model_post_init(self, context) -> None:
        self._encoding = get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self._encoding.encode_ordinary(text))

    def get_max_tokens(self) -> int:
        return self.max_length

    def get_tokenizer(self) -> Encoding:
        return self._encoding
