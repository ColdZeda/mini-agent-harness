"""LLM 响应解析：从原始响应里提取思考过程、工具调用、最终答案。

解析器的职责边界很窄——只做「字段搬运 + 结构校验」，不做业务判断。
例如「有 tool_calls 就继续 loop」这种决策在 runtime，不在这里。
"""

from __future__ import annotations

from ..protocol import ParsedResponse, ToolCall
from .client import RawCompletion


class ParseError(Exception):
    """响应结构无法解析成我们期望的形状。"""


def parse_completion(raw: RawCompletion) -> ParsedResponse:
    """把原始响应翻译成 ParsedResponse。

    处理的现实问题：

    - ``tool_calls`` 可能缺 id（某些供应商不返回），补一个可追踪的占位 id
    - ``arguments`` 是 JSON 字符串，可能非法 —— 不抛错，标记在 ToolCall 上
    - 模型可能同时给 content 和 tool_calls（先说一句话再调工具），两者都保留
    """
    tool_calls: list[ToolCall] = []

    for index, raw_call in enumerate(raw.tool_calls):
        call_id = raw_call.get("id") or f"call_{index}"
        name = raw_call.get("name") or ""
        raw_args = raw_call.get("arguments") or ""

        if not name:
            raise ParseError(f"第 {index} 个 tool_call 缺少函数名")

        tool_calls.append(ToolCall.from_raw(call_id, name, raw_args))

    return ParsedResponse(
        text=raw.content,
        tool_calls=tool_calls,
        reasoning=raw.reasoning,
        raw_finish_reason=raw.finish_reason,
    )
