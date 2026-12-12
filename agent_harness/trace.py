"""可观测：工具调用 trace 与 loop 步骤记录。

trace 是独立模块，runtime 通过它记录每一步，
trace 只接收“发生了什么”，不认识 runtime 的内部结构；
因此测试可以直接断言 trace，
而不用去翻 runtime 的私有状态
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class ToolTrace:
    """一次工具调用的完整记录。"""

    call_id: str
    name: str
    arguments: dict[str, Any]
    result: str
    ok: bool
    elapsed_ms: float
    error: str = ""


@dataclass(slots=True)
class StepTrace:
    """loop 里的一步（一次 LLM 往返或一次工具执行）。"""

    turn: int
    kind: str  # "llm" / "tool" / "final"
    detail: str
    elapsed_ms: float = 0.0


class Tracer:
    """收集 trace。

    ``max_tool_chars`` 用来截断超长结果，避免把整篇文档塞进内存里的 trace。
    一条工具结果可能几千字，全存进内存和日志既占地方也读不动
    截断只影响记录，不影响回给模型的 content。
    """

    def __init__(self, max_tool_chars: int = 2000) -> None:
        self.max_tool_chars = max_tool_chars
        self.tool_calls: list[ToolTrace] = []
        self.steps: list[StepTrace] = []

    def record_tool(
        self,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
        result: str,
        *,
        ok: bool = True,
        elapsed_ms: float = 0.0,
        error: str = "",
    ) -> ToolTrace:
        if len(result) <= self.max_tool_chars:
            clipped = result
        else:
            clipped = result[: self.max_tool_chars] + "…（已截断）"
        record = ToolTrace(
            call_id=call_id,
            name=name,
            arguments=dict(arguments),
            result=clipped,
            ok=ok,
            elapsed_ms=round(elapsed_ms, 2),
            error=error,
        )
        self.tool_calls.append(record)
        return record

    def record_step(self, turn: int, kind: str, detail: str, elapsed_ms: float = 0.0) -> None:
        self.steps.append(
            StepTrace(turn=turn, kind=kind, detail=detail, elapsed_ms=round(elapsed_ms, 2))
        )

    def to_dict(self) -> dict[str, Any]:
        """导出成可 JSON 序列化的结构，随 session 一起落盘。"""
        return {
            "tool_calls": [asdict(t) for t in self.tool_calls],
            "steps": [asdict(s) for s in self.steps],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def summary(self) -> str:
        """给人看的一行摘要，CLI 用。"""
        failed = sum(1 for t in self.tool_calls if not t.ok)
        total_ms = sum(t.elapsed_ms for t in self.tool_calls)
        calls = len(self.tool_calls)
        steps = len(self.steps)
        return (
            f"工具调用 {calls} 次（失败 {failed}）"
            f"，累计 {total_ms:.1f}ms"
            f"，loop {steps} 步"
        )


class _Clock:
    """简单的计时上下文管理器，避免到处写 time.perf_counter。"""

    def __enter__(self) -> _Clock:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000


def timed() -> _Clock:
    return _Clock()
