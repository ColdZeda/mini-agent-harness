"""LLM 客户端：只负责发请求、收原始响应。

解析在 ``parser.py``，这里不做任何字段解读——这样换供应商或换协议时
只需要改 parser，不用动客户端。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

#: 测试里 monkeypatch 掉，避免真睡
_SLEEP = time.sleep

#: 没有 status_code 的异常，靠类名判定（不 import openai，保持延迟导入）
_RETRYABLE_NAMES = {"APIConnectionError", "APITimeoutError", "APIConnectionTimeoutError"}


def _retryable(exc: BaseException) -> bool:
    """429 / 5xx / 连接类异常才重试；401/403 及其他立即抛。"""
    status = getattr(exc, "status_code", None)
    if status == 429 or (isinstance(status, int) and status >= 500):
        return True
    return type(exc).__name__ in _RETRYABLE_NAMES


def _with_retry(fn: Callable[[], Any], max_retries: int = 2) -> Any:
    """只包原始 SDK 调用：重试期内拿到的是原始异常，status_code 还在。"""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not _retryable(exc):
                raise
            _SLEEP(0.5 * (2**attempt))


@dataclass(slots=True)
class RawCompletion:
    """接口返回的原始内容，尚未解析。"""

    content: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str
    reasoning: str = ""


class LLMClient(Protocol):
    """runtime 依赖的最小接口。

    真实实现走 openai SDK；测试用脚本化的 fake 实现同一签名，
    这样 runtime 的测试完全不碰网络。
    """

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> RawCompletion:
        ...


class LLMError(Exception):
    """LLM 调用失败（网络、鉴权、限流、响应结构异常）。"""


class OpenAICompatibleClient:
    """基于 openai SDK 的 OpenAI 兼容客户端。

    key 只从环境变量读，代码里不出现任何密钥。
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise LLMError("缺少 LLM_API_KEY，请检查 .env 或环境变量")

        from openai import OpenAI  # 延迟导入：测试用 fake client，不需要装 SDK

        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> RawCompletion:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            # 重试包住原始 SDK 调用，try/except 仍在外面做归一化
            response = _with_retry(lambda: self._client.chat.completions.create(**kwargs))
        except Exception as exc:  # SDK 异常种类多，统一成 LLMError
            raise LLMError(f"LLM 调用失败：{type(exc).__name__}: {exc}") from exc

        if not response.choices:
            raise LLMError("LLM 返回空 choices")

        choice = response.choices[0]
        message = choice.message

        raw_calls: list[dict[str, Any]] = []
        for call in getattr(message, "tool_calls", None) or []:
            fn = getattr(call, "function", None)
            if fn is None:
                continue
            raw_calls.append(
                {
                    "id": getattr(call, "id", "") or "",
                    "name": getattr(fn, "name", "") or "",
                    "arguments": getattr(fn, "arguments", "") or "",
                }
            )

        # 部分供应商把思考过程放在 reasoning_content / reasoning 字段
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""

        return RawCompletion(
            content=getattr(message, "content", None) or "",
            tool_calls=raw_calls,
            finish_reason=getattr(choice, "finish_reason", "") or "",
            reasoning=reasoning,
        )
