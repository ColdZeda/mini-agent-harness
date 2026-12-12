"""工具注册表。

只有注册进来的工具才对模型可见。注册表同时负责：

- 按名字查工具
- 导出给接口的 tools 数组
- 按名字分发调用（未注册的名字返回可恢复错误，而不是让 loop 崩掉）
"""

from __future__ import annotations

import json
import threading
from typing import Any, Callable, Iterator

from pydantic import BaseModel

from .base import Tool, ToolContext, ToolError
from ..protocol import ToolCall

#: 工具执行超时（秒）。模块级常量，不做每工具可配。
_TIMEOUT_S = 10.0


class ToolRegistry:
    """名字 -> 工具 的容器。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        params_model: type[BaseModel],
        handler: Any,
    ) -> Tool:
        """注册一个工具。同名覆盖会抛错，避免静默替换。"""
        if name in self._tools:
            raise ValueError(f"工具 {name!r} 已注册")
        tool = Tool(name=name, description=description, params_model=params_model, handler=handler)
        self._tools[name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def to_wire(self) -> list[dict[str, Any]]:
        """导出给接口的 tools 数组。空注册表返回空列表，不发 tools 字段。"""
        return [tool.to_wire() for tool in self._tools.values()]

    def dispatch(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
        """按名字分发一次调用。

        未注册的名字抛 ``ToolError``，不在这里吞掉：runtime 会把它转成
        一条 tool 消息回给模型——模型经常记错甚至捏造工具名，让它自己改，
        比整个 run 失败好。
        """
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self.names) or "（无）"
            raise ToolError(f"未知工具 {name!r}。可用工具：{available}")


        call = ToolCall(id="", name=name, arguments=arguments)
        return _run_with_timeout(lambda: tool.execute(call, ctx), _TIMEOUT_S)


def _run_with_timeout(fn: Callable[[], str], timeout: float) -> str:
    """在 daemon 线程里跑工具，超时就放弃等待。

    注意这是「放弃等待」不是「取消」：Python 杀不掉线程，超时后工具线程仍会
    跑到自然结束，可能继续写 trace 或文件。这是已知边界，写在 README 里。
    """
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # 线程内异常必须自己兜住，否则会人间蒸发
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        raise ToolError(f"工具执行超时（>{timeout:g}s），已放弃等待")
    if "error" in box:
        raise box["error"]

    value = box.get("value", "")
    # pydantic 只保证输入合法，不保证 handler 返回 str；trace 会对 result 做 len/切片
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, default=str)
    return value
