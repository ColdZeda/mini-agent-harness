"""补充测试：schema 拒绝多余参数、remember 接线、跨 run 追问、超时、重试。"""

from __future__ import annotations

import pytest

from agent_harness.protocol import Role, StopReason
from agent_harness.session import Session
from agent_harness.tools import ToolError


class TestSchemaRejectsExtra:
    """schema 声明 additionalProperties: false，校验就必须真的拒。"""

    def test_wire_declares_no_extra(self, registry):
        params = registry.get("calculator").parameters
        assert params["additionalProperties"] is False

    def test_extra_argument_rejected(self, registry, tool_ctx):
        """模型瞎传参数时必须报错，而不是静默忽略。"""
        with pytest.raises(ToolError) as exc:
            registry.dispatch("calculator", {"expression": "1+1", "hack": 1}, tool_ctx)
        assert "不认识的参数" in str(exc.value)
        assert "hack" in str(exc.value)

    def test_error_lists_allowed_fields(self, registry, tool_ctx):
        """错误信息要列出允许的参数，模型才改得对。"""
        with pytest.raises(ToolError) as exc:
            registry.dispatch("calculator", {"nope": 1}, tool_ctx)
        assert "expression" in str(exc.value)


class TestRemember:
    """remember 工具与 memory 的接线。"""

    def test_registered_in_wire(self, registry):
        names = [t["function"]["name"] for t in registry.to_wire()]
        assert "remember" in names

    def test_disabled_by_default(self, registry, tool_ctx):
        """没注入 memory 时工具可见但不可用。"""
        with pytest.raises(ToolError) as exc:
            registry.dispatch("remember", {"text": "x"}, tool_ctx)
        assert "记忆未启用" in str(exc.value)

    def test_writes_and_recalls(self, session_dir, tool_ctx):
        from agent_harness.memory import MemoryStore
        from agent_harness.tools import build_default_registry

        memory = MemoryStore(session_dir / "m.json")
        reg = build_default_registry(session_dir=session_dir, docs_dir=session_dir, memory=memory)

        result = reg.dispatch("remember", {"text": "用户住在广州", "tags": ["城市"]}, tool_ctx)
        assert "已记住" in result

        recalled = memory.recall(session_id="test-session", query="广州")
        assert "广州" in recalled

    def test_runtime_wires_memory(self, session_dir, registry):
        """接线测试：走 runtime 跑一轮，模型调 remember 后 memory 里真有条目。"""
        from agent_harness.context import ContextBuilder, ContextConfig
        from agent_harness.memory import MemoryStore
        from agent_harness.runtime import AgentRuntime
        from agent_harness.session import SessionStore
        from agent_harness.tools import build_default_registry
        from conftest import FakeLLM

        memory = MemoryStore(session_dir / "m.json")
        reg = build_default_registry(session_dir=session_dir, docs_dir=session_dir, memory=memory)
        llm = FakeLLM(
            [
                {"tools": [{"name": "remember", "args": {"text": "用户叫小王"}}]},
                {"text": "好的"},
            ]
        )
        runtime = AgentRuntime(
            llm=llm,
            registry=reg,
            store=SessionStore(session_dir),
            context=ContextBuilder(ContextConfig()),
            memory_provider=memory,
        )
        runtime.run(Session(id="s1"), "我叫小王")

        assert len(memory.load()) == 1
        assert memory.load()[0].text == "用户叫小王"


class TestRoundTripTypes:
    """save→load 往返后类型必须还原（守 asdict 序列化）。"""

    def test_tool_calls_restored_as_objects(self, session_dir):
        from agent_harness.protocol import Message, Role, ToolCall
        from agent_harness.session import Session, SessionStore

        store = SessionStore(session_dir)
        session = Session(id="rt")
        session.append(
            Message.assistant(
                tool_calls=[ToolCall(id="c1", name="todo", arguments={"action": "list"})]
            )
        )
        session.append(Message.tool("c1", "todo", "当前没有待办。"))
        store.save(session)

        loaded = store.load("rt")
        first, second = loaded.messages

        assert first.role is Role.ASSISTANT
        assert isinstance(first.tool_calls[0], ToolCall)
        assert first.tool_calls[0].id == "c1"
        assert first.tool_calls[0].arguments == {"action": "list"}
        assert second.role is Role.TOOL
        assert second.tool_call_id == "c1"

    def test_wire_still_works_after_reload(self, session_dir):
        """往返后 to_wire() 不能炸 —— role 必须是 Role 而不是 str。"""
        from agent_harness.protocol import Message, ToolCall
        from agent_harness.session import Session, SessionStore

        store = SessionStore(session_dir)
        session = Session(id="rt2")
        session.append(
            Message.assistant(tool_calls=[ToolCall(id="c1", name="todo", arguments={})])
        )
        session.append(Message.tool("c1", "todo", "ok"))
        store.save(session)

        wire = store.load("rt2").messages[0].to_wire()
        assert wire["tool_calls"][0]["id"] == "c1"


class TestFollowUp:
    """题面点名：支持追问（纯对话 + 带工具）。"""

    def test_pure_dialogue_followup(self, make_runtime):
        """第二轮 run 能看见第一轮的问答。"""
        runtime, llm = make_runtime(
            [
                {"text": "我叫小王"},
                {"text": "你叫小王"},
            ]
        )
        session = Session(id="s1")

        runtime.run(session, "我叫什么")
        result = runtime.run(session, "我刚才说了什么")

        assert result.answer == "你叫小王"
        second = llm.calls[1]["messages"]
        assert any(m["content"] == "我叫什么" for m in second)
        assert any(m["content"] == "我叫小王" for m in second)

    def test_tool_followup(self, make_runtime):
        """带工具的追问：第二轮能看见第一轮的工具结果。"""
        runtime, llm = make_runtime(
            [
                {"tools": [{"name": "weather", "args": {"city": "北京"}}]},
                {"text": "北京晴"},
                {"text": "刚才查的是北京"},
            ]
        )
        session = Session(id="s1")

        runtime.run(session, "北京天气")
        result = runtime.run(session, "我刚才查了哪")

        assert result.answer == "刚才查的是北京"
        third = llm.calls[2]["messages"]
        assert any(m["role"] == "tool" for m in third)

    def test_followup_after_reload(self, make_runtime, session_dir):
        """跨进程续聊：从磁盘读回来也能追问。"""
        from agent_harness.session import SessionStore

        runtime, _ = make_runtime(
            [
                {"text": "记住了"},
                {"text": "你说过第一句话"},
            ]
        )
        session = runtime.store.load_or_create("resume")
        runtime.run(session, "第一句话")

        reloaded = SessionStore(session_dir).load("resume")
        result = runtime.run(reloaded, "我之前说了什么")
        assert result.answer == "你说过第一句话"


class TestToolTimeout:
    """工具超时：放弃等待，不是取消。"""

    def test_timeout_raises(self, registry, tool_ctx, monkeypatch):
        import time

        from pydantic import BaseModel

        from agent_harness.tools import registry as reg_module

        class SlowParams(BaseModel):
            pass

        def slow(*, ctx) -> str:
            time.sleep(0.2)
            return "不该走到这里"

        registry.register("slow", "慢工具", SlowParams, slow)
        monkeypatch.setattr(reg_module, "_TIMEOUT_S", 0.02)

        with pytest.raises(ToolError) as exc:
            registry.dispatch("slow", {}, tool_ctx)
        assert "超时" in str(exc.value)

    def test_fast_tool_not_affected(self, registry, tool_ctx):
        result = registry.dispatch("calculator", {"expression": "1+1"}, tool_ctx)
        assert result.endswith("= 2")


class TestCompressSummary:
    """压缩摘要里要有用户请求和工具名。"""

    def test_summary_has_asks_and_tools(self):
        from agent_harness.context import ContextBuilder, ContextConfig
        from agent_harness.protocol import Message, ToolCall

        builder = ContextBuilder(ContextConfig(keep_recent=2))
        history = [
            Message.user("北京天气怎么样"),
            Message.assistant(
                tool_calls=[ToolCall(id="c1", name="weather", arguments={})]
            ),
            Message.tool("c1", "weather", "北京晴"),
            Message.user("再查上海"),
            Message.assistant("好的"),
        ]
        new, dropped = builder.compress(history)

        assert dropped > 0
        note = new[0]
        assert note.role is Role.SYSTEM
        assert "北京天气怎么样" in note.content
        assert "weather" in note.content

    def test_old_note_not_counted_as_ask(self):
        """上一条摘要不能被当成一次用户请求。"""
        from agent_harness.context import ContextBuilder, ContextConfig
        from agent_harness.protocol import Message

        builder = ContextBuilder(ContextConfig(keep_recent=2))
        history = [
            Message.system("[context 已压缩] 省略 5 条 / 2 轮\n用户曾请求：「旧的请求」"),
            Message.user("新的请求"),
            Message.assistant("好的"),
            Message.user("最新"),
        ]
        new, _ = builder.compress(history)

        assert "旧的请求" not in new[0].content
        assert "新的请求" in new[0].content
