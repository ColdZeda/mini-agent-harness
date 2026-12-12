"""消息与工具调用的数据结构。

整个 runtime 内部只流通这一套类型，LLM 原始响应在 ``llm/parser.py`` 里
被翻译成这里的结构，之后 runtime 不再关心供应商的字段名。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    """OpenAI 兼容接口的四种消息角色。"""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(slots=True)
class ToolCall:
    """一次工具调用的请求。"""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_raw(cls, call_id: str, name: str, raw_arguments: str) -> ToolCall:
        """从接口返回的原始字段构造。

        ``arguments`` 在接口里是 JSON 字符串，模型偶尔会写出非法 JSON。
        这里不抛异常，而是把解析失败的事实记在 ``_parse_error`` 里，
        交给 runtime 以工具错误的形式回传给模型，让它自己改。
        """
        try:
            parsed = json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError as exc:
            return cls(id=call_id, name=name, arguments={"_parse_error": str(exc)})
        if not isinstance(parsed, dict):
            return cls(id=call_id, name=name, arguments={"_parse_error": "arguments 不是 JSON 对象"})
        return cls(id=call_id, name=name, arguments=parsed)

    @property
    def has_parse_error(self) -> bool:
        return "_parse_error" in self.arguments


@dataclass(slots=True)
class Message:
    """context 里的一条消息。

    四个字段对应接口的四个消息类型，额外保留 ``reasoning`` 存放模型的
    思考过程——它只用于 trace 和展示，不回传给模型，避免污染 context。
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    reasoning: str = ""

    def to_wire(self) -> dict[str, Any]:
        """转成接口要求的字典。

        关键点：assistant 消息里的 ``tool_calls`` 必须回填，且每条都要带
        ``id``；tool 消息必须带 ``tool_call_id``。少了任何一边，下一轮
        接口会直接报「tool_call 没有对应结果」。
        """
        payload: dict[str, Any] = {"role": self.role.value}

        if self.role is Role.TOOL:
            payload["content"] = self.content
            payload["tool_call_id"] = self.tool_call_id
            if self.name:
                payload["name"] = self.name
            return payload

        # assistant 发起工具调用时 content 允许为空字符串，但不能缺字段
        payload["content"] = self.content or ""
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in self.tool_calls
            ]
        return payload

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(
        cls,
        content: str = "",
        *,
        tool_calls: list[ToolCall] | None = None,
        reasoning: str = "",
    ) -> Message:
        return cls(
            role=Role.ASSISTANT,
            content=content,
            tool_calls=list(tool_calls or []),
            reasoning=reasoning,
        )

    @classmethod
    def tool(cls, tool_call_id: str, name: str, content: str) -> Message:
        return cls(
            role=Role.TOOL,
            content=content,
            tool_call_id=tool_call_id,
            name=name,
        )



class StopReason(str, Enum):
    """一次 run 结束的原因。"""

    FINAL_ANSWER = "final_answer"      # 模型给出最终答案
    MAX_TURNS = "max_turns"            # 触达轮次上限，强制收尾
    ERROR = "error"                    # LLM 调用失败

@dataclass(slots=True)
class ParsedResponse:
    """解析后的模型响应。

    ``text`` 与 ``tool_calls`` 互斥：模型要么想调工具，要么想回话。
    解析器不做判断，只负责把字段摆出来，判断在 runtime。
    """

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    raw_finish_reason: str = ""

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)