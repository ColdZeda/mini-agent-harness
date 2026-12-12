"""llm 包：先只导出 client 这一层的四个名字。

parser 那行等 ``parser.py`` 写完再加。
"""

from .client import LLMClient, LLMError, OpenAICompatibleClient, RawCompletion

__all__ = ["LLMClient", "LLMError", "OpenAICompatibleClient", "RawCompletion"]
