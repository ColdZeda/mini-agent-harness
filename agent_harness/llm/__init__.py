"""LLM 层：客户端与响应解析。"""

from .client import LLMClient, LLMError, OpenAICompatibleClient, RawCompletion
from .parser import ParseError, parse_completion

__all__ = ["LLMClient", "LLMError", "OpenAICompatibleClient", "RawCompletion", "ParseError", "parse_completion"]
