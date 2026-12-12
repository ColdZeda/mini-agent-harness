"""工具定义与执行上下文。

设计要点：

- 工具的业务函数只写自己的参数，``ctx`` 是 keyword-only 不进 schema，
  所以模型看不见、也伪造不了当前session。
- 参数校验交给 pydantic，schema 也直接从 pydantic 模型导出，
  schema 与校验共用一份 pydantic 模型
  避免「schema 写一份、校验写一份」两处真相。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ..protocol import ToolCall
from ..trace import Tracer


@dataclass(slots=True)
class ToolContext:
    """运行时注入给工具的环境信息。

    只放「工具执行需要、但模型不该决定」的东西。
    """

    session_id: str
    tracer: Tracer


class ToolError(Exception):
    """工具内部的可预期错误。

    工具应该抛这个而不是让任意异常穿透到 runtime——runtime 会把它转成
    一条 tool 消息回给模型，模型有机会自己纠正参数重试。
     参数不对、找不到东西、算不出来——这类错误应该抛它。runtime 会把它
    转成一条 tool 消息回给模型，模型还有机会改参数重来；
    至于其它异常，属于「不该发生」，会让这次 run 直接中断。
    """


class Tool:
    """一个可被模型调用的工具。

     对外三件套：``name`` / ``description`` / ``params_model``，
    模型的参数 schema 由 ``params_model`` 生成。
    ``handler`` 是真正的执行函数，不对外暴露。
    """

    def __init__(
        self,
        name: str,
        description: str,
        params_model: type[BaseModel],
        handler: Callable[..., str],
    ) -> None:
        self.name = name
        self.description = description
        self.params_model = params_model
        self.handler = handler

    @property
    def parameters(self) -> dict[str, Any]:
        """导出为 OpenAI function calling 的 parameters schema。"""
        schema = self.params_model.model_json_schema()
        schema.pop("title", None)
        # 与 execute 里的显式拒绝成对：schema 声明不允许额外字段，校验就必须真的拒
        # 这句在接口里只是声明，模型不一定守；真正的拦截在 execute 里，两处必须成对
        schema["additionalProperties"] = False
        return schema

    def to_wire(self) -> dict[str, Any]:
        """转成接口 tools 数组里的一项。
         形如 {"type": "function", "function": {name, description, parameters}}。
        """

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def execute(self, call: ToolCall, ctx: ToolContext) -> str:
        """校验参数并执行。

        返回值永远是字符串——tool 消息的 content 必须是文本。
        参数校验失败抛 ``ToolError``，由 runtime 捕获后回传给模型。
        """
        allowed = set(self.params_model.model_fields)
        extra = set(call.arguments) - allowed
        if extra:
            raise ToolError(
                f"不认识的参数：{sorted(extra)}；允许的参数：{sorted(allowed)}"
            )

        try:
            validated = self.params_model.model_validate(call.arguments)
        except ValidationError as exc:
            detail = "；".join(f"{e['loc']}：{e['msg']}" for e in exc.errors())
            raise ToolError(f"参数校验失败：{detail}") from exc

        kwargs = validated.model_dump()
        return self.handler(**kwargs, ctx=ctx)
