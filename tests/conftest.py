"""测试夹具：脚本化 fake LLM + 临时 session 目录。

fake LLM 实现与真实客户端相同的 complete 签名，所以 runtime 的测试
完全不碰网络，也不需要 monkeypatch。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent_harness.llm import RawCompletion
from agent_harness.tools import ToolContext, build_default_registry
from agent_harness.trace import Tracer


class FakeLLM:
    """按预设脚本依次返回响应的假客户端。

    每项是一个 dict：
      {"text": "..."}                        -> 直接回复
      {"tools": [{"name": ..., "args": ...}]} -> 要求调用工具
      {"raise": "错误信息"}                    -> 模拟调用失败
    """

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> RawCompletion:
        self.calls.append({"messages": messages, "tools": tools})

        if not self.script:
            return RawCompletion(content="脚本已耗尽", tool_calls=[], finish_reason="stop")

        step = self.script.pop(0)

        if "raise" in step:
            from agent_harness.llm import LLMError

            raise LLMError(step["raise"])

        raw_calls = []
        for index, call in enumerate(step.get("tools", [])):
            args = call.get("args", {})
            raw_calls.append(
                {
                    "id": call.get("id") or f"call_{index}",
                    "name": call["name"],
                    "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                }
            )

        return RawCompletion(
            content=step.get("text", ""),
            tool_calls=raw_calls,
            finish_reason="tool_calls" if raw_calls else "stop",
            reasoning=step.get("reasoning", ""),
        )


@pytest.fixture
def session_dir(tmp_path: Path) -> Path:
    """每个测试一个独立的 session 目录。"""
    path = tmp_path / "sessions"
    path.mkdir()
    return path


@pytest.fixture
def registry(session_dir: Path):
    return build_default_registry(session_dir=session_dir, docs_dir=session_dir)


@pytest.fixture
def tool_ctx(session_dir: Path) -> ToolContext:
    return ToolContext(session_id="test-session", tracer=Tracer())


@pytest.fixture
def make_runtime(session_dir: Path, registry):
    """工厂：传入脚本就能得到一个装好依赖的 runtime。"""
    from agent_harness.context import ContextBuilder, ContextConfig
    from agent_harness.runtime import AgentRuntime
    from agent_harness.session import SessionStore

    def factory(script: list[dict[str, Any]], **context_kwargs: Any) -> tuple[AgentRuntime, FakeLLM]:
        llm = FakeLLM(script)
        runtime = AgentRuntime(
            llm=llm,
            registry=registry,
            store=SessionStore(session_dir),
            context=ContextBuilder(ContextConfig(**context_kwargs)),
        )
        return runtime, llm

    return factory
