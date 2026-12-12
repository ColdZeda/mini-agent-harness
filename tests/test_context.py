"""Context 测试：拼装、轮次上限、截断压缩。"""

from __future__ import annotations

import pytest

from agent_harness.context import ContextBuilder, ContextConfig, render_tool_result
from agent_harness.protocol import Message, Role, ToolCall


class TestConfig:
    def test_rejects_zero_turns(self):
        with pytest.raises(ValueError):
            ContextConfig(max_turns=0)

    def test_rejects_keep_recent_below_two(self):
        with pytest.raises(ValueError):
            ContextConfig(keep_recent=1)

    def test_rejects_max_messages_below_keep_recent(self):
        with pytest.raises(ValueError):
            ContextConfig(max_messages=5, keep_recent=10)


class TestBuild:
    """拼装顺序。"""

    def test_system_first(self):
        builder = ContextBuilder()
        messages = builder.build([Message.user("hi")])
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_history_in_order(self):
        builder = ContextBuilder()
        history = [
            Message.user("第一句"),
            Message.assistant("第一答"),
            Message.user("第二句"),
        ]
        messages = builder.build(history)
        assert len(messages) == 4
        assert messages[1]["content"] == "第一句"
        assert messages[3]["content"] == "第二句"

    def test_memory_goes_into_system(self):
        """召回的记忆必须进 system，不能变成 user 消息。"""
        builder = ContextBuilder()
        messages = builder.build([Message.user("hi")], memory="- 用户喜欢简洁")
        assert "既有记忆" in messages[0]["content"]
        assert "用户喜欢简洁" in messages[0]["content"]
        assert all(m["role"] != "user" or m["content"] != "- 用户喜欢简洁" for m in messages)

    def test_empty_history_still_has_system(self):
        builder = ContextBuilder()
        messages = builder.build([])
        assert len(messages) == 1

    def test_tool_call_wire_format(self):
        """assistant 的 tool_calls 回填格式必须完整。"""
        builder = ContextBuilder()
        history = [
            Message.assistant(
                tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "1+1"})]
            ),
            Message.tool("c1", "calculator", "2"),
        ]
        messages = builder.build(history)

        assistant = messages[1]
        assert assistant["tool_calls"][0]["id"] == "c1"
        assert assistant["tool_calls"][0]["type"] == "function"
        assert assistant["tool_calls"][0]["function"]["name"] == "calculator"

        tool_msg = messages[2]
        assert tool_msg["tool_call_id"] == "c1"

    def test_reasoning_not_sent_to_model(self):
        """思考过程只用于 trace，不应该回传给模型。"""
        builder = ContextBuilder()
        messages = builder.build([Message.assistant("答", reasoning="内心戏")])
        assert "内心戏" not in str(messages)


class TestCompress:
    """截断压缩。"""

    def test_no_compress_when_short(self):
        builder = ContextBuilder(ContextConfig(max_messages=100, keep_recent=10))
        history = [Message.user(f"m{i}") for i in range(5)]
        new, dropped = builder.compress(history)
        assert dropped == 0
        assert len(new) == 5

    def test_drops_oldest(self):
        builder = ContextBuilder(ContextConfig(keep_recent=3))
        history = [Message.user(f"m{i}") for i in range(10)]
        new, dropped = builder.compress(history)

        assert dropped == 7
        assert any("已压缩" in m.content for m in new if m.role is Role.SYSTEM)
        assert new[-1].content == "m9"

    def test_keeps_recent(self):
        builder = ContextBuilder(ContextConfig(keep_recent=4))
        history = [Message.user(f"m{i}") for i in range(20)]
        new, _ = builder.compress(history)
        contents = [m.content for m in new if m.role is Role.USER]
        assert contents == ["m16", "m17", "m18", "m19"]

    def test_needs_compress_threshold(self):
        builder = ContextBuilder(ContextConfig(max_messages=5, keep_recent=3))
        assert not builder.needs_compress([Message.user("x")] * 5)
        assert builder.needs_compress([Message.user("x")] * 6)

    def test_note_message_inserted(self):
        """压缩后要留一条说明，否则模型不知道前面被省略了。"""
        builder = ContextBuilder(ContextConfig(keep_recent=2))
        history = [Message.user(f"m{i}") for i in range(10)]
        new, dropped = builder.compress(history)

        notes = [m for m in new if m.role is Role.SYSTEM]
        assert len(notes) == 1
        assert str(dropped) in notes[0].content

    def test_original_list_not_mutated(self):
        """compress 不应该改原列表，否则调用方会丢数据。"""
        builder = ContextBuilder(ContextConfig(keep_recent=2))
        history = [Message.user(f"m{i}") for i in range(10)]
        builder.compress(history)
        assert len(history) == 10


class TestCompressToolPairSafety:
    """压缩不能拆散 tool_call 与其结果。"""

    def test_cut_never_lands_on_tool_result(self):
        """切点处不能是 tool 消息。"""
        builder = ContextBuilder(ContextConfig(keep_recent=2))
        history = [
            Message.user("算一下"),
            Message.assistant(
                tool_calls=[ToolCall(id="c1", name="calculator", arguments={})]
            ),
            Message.tool("c1", "calculator", "2"),
            Message.assistant("结果是 2"),
            Message.user("再算一个"),
        ]
        new, dropped = builder.compress(history)

        # 保留区里不能出现孤立的 tool 消息（前面没有对应的 assistant）
        for index, message in enumerate(new):
            if message.role is Role.TOOL:
                assert index > 0
                assert new[index - 1].role is Role.ASSISTANT

    def test_every_tool_call_has_result(self):
        """保留区里每个 tool_call 都要有对应的 tool 结果。"""
        builder = ContextBuilder(ContextConfig(keep_recent=4))
        history = [
            Message.user("u1"),
            Message.assistant(tool_calls=[ToolCall(id="c1", name="x", arguments={})]),
            Message.tool("c1", "x", "r1"),
            Message.user("u2"),
            Message.assistant(tool_calls=[ToolCall(id="c2", name="x", arguments={})]),
            Message.tool("c2", "x", "r2"),
            Message.assistant("done"),
        ]
        new, _ = builder.compress(history)

        call_ids = {c.id for m in new if m.role is Role.ASSISTANT for c in m.tool_calls}
        result_ids = {m.tool_call_id for m in new if m.role is Role.TOOL}
        assert call_ids == result_ids

    def test_tool_result_without_call_removed(self):
        """孤立的 tool 结果（对应的 assistant 被丢了）必须一起丢掉。"""
        builder = ContextBuilder(ContextConfig(keep_recent=2))
        history = [
            Message.user("u1"),
            Message.assistant(tool_calls=[ToolCall(id="c1", name="x", arguments={})]),
            Message.tool("c1", "x", "r1"),
            Message.user("u2"),
            Message.assistant("done"),
        ]
        new, _ = builder.compress(history)
        for index, message in enumerate(new):
            if message.role is Role.TOOL:
                assert new[index - 1].role is Role.ASSISTANT


class TestRenderToolResult:
    def test_ok_passthrough(self):
        assert render_tool_result("x", "结果") == "结果"

    def test_error_prefixed(self):
        result = render_tool_result("x", "炸了", ok=False)
        assert "失败" in result
        assert "炸了" in result
