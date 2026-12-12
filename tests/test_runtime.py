"""主循环测试：loop 分支、工具执行、轮次上限、异常处理、trace。"""

from __future__ import annotations

from agent_harness.protocol import Role, StopReason
from agent_harness.session import Session


class TestDirectAnswer:
    """模型不调工具 -> 直接返回。"""

    def test_returns_final_answer(self, make_runtime):
        runtime, llm = make_runtime([{"text": "你好"}])
        session = Session(id="s1")
        result = runtime.run(session, "hi")

        assert result.answer == "你好"
        assert result.stop_reason is StopReason.FINAL_ANSWER
        assert result.turns == 1

    def test_no_tool_executed(self, make_runtime):
        runtime, _ = make_runtime([{"text": "你好"}])
        result = runtime.run(Session(id="s1"), "hi")
        assert result.tracer.tool_calls == []

    def test_tools_still_offered(self, make_runtime):
        """即使模型没调工具，请求里也应该带上了工具清单。"""
        runtime, llm = make_runtime([{"text": "你好"}])
        runtime.run(Session(id="s1"), "hi")
        assert len(llm.calls[0]["tools"]) > 0


class TestToolCallLoop:
    """模型调工具 -> 执行 -> 回填 -> 再问 -> 最终答案。"""

    def test_single_tool_round_trip(self, make_runtime):
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": {"expression": "1+1"}}]},
                {"text": "结果是 2"},
            ]
        )
        session = Session(id="s1")
        result = runtime.run(session, "1+1 等于几")

        assert result.answer == "结果是 2"
        assert result.stop_reason is StopReason.FINAL_ANSWER
        assert result.turns == 2
        assert len(result.tracer.tool_calls) == 1
        assert result.tracer.tool_calls[0].name == "calculator"
        assert result.tracer.tool_calls[0].ok

    def test_tool_result_appended_as_tool_message(self, make_runtime):
        """工具结果必须以 tool 角色回填，且带 tool_call_id。"""
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": {"expression": "1+1"}, "id": "abc"}]},
                {"text": "2"},
            ]
        )
        session = Session(id="s1")
        runtime.run(session, "算一下")

        tool_messages = [m for m in session.messages if m.role is Role.TOOL]
        assert len(tool_messages) == 1
        assert tool_messages[0].tool_call_id == "abc"
        assert tool_messages[0].name == "calculator"

    def test_assistant_message_keeps_tool_calls(self, make_runtime):
        """发起调用的 assistant 消息必须保留 tool_calls，否则下一轮接口会报错。"""
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": {"expression": "1+1"}, "id": "abc"}]},
                {"text": "2"},
            ]
        )
        session = Session(id="s1")
        runtime.run(session, "算一下")

        assistants = [m for m in session.messages if m.role is Role.ASSISTANT]
        assert assistants[0].tool_calls[0].id == "abc"

    def test_multi_turn_tools(self, make_runtime):
        """连续两轮工具调用后再收尾。"""
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "weather", "args": {"city": "北京"}}]},
                {"tools": [{"name": "todo", "args": {"action": "add", "text": "带伞"}}]},
                {"text": "北京晴，已记待办"},
            ]
        )
        result = runtime.run(Session(id="s1"), "查天气并记待办")

        assert result.turns == 3
        assert len(result.tracer.tool_calls) == 2
        assert result.answer == "北京晴，已记待办"

    def test_parallel_tool_calls_in_one_turn(self, make_runtime):
        """一轮里模型可以要求调多个工具。"""
        runtime, _ = make_runtime(
            [
                {
                    "tools": [
                        {"name": "weather", "args": {"city": "北京"}, "id": "a"},
                        {"name": "weather", "args": {"city": "上海"}, "id": "b"},
                    ]
                },
                {"text": "查完了"},
            ]
        )
        result = runtime.run(Session(id="s1"), "北京上海天气")
        assert len(result.tracer.tool_calls) == 2

    def test_second_request_sees_tool_result(self, make_runtime):
        """第二轮请求的 messages 里必须包含上一轮的工具结果。"""
        runtime, llm = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": {"expression": "2+2"}}]},
                {"text": "4"},
            ]
        )
        runtime.run(Session(id="s1"), "算")

        second_messages = llm.calls[1]["messages"]
        assert any(m["role"] == "tool" for m in second_messages)


class TestMaxTurns:
    """轮次上限。"""

    def test_stops_at_limit(self, make_runtime):
        """模型一直要调工具 -> 到上限强制收尾。"""
        script = [
            {"tools": [{"name": "calculator", "args": {"expression": "1+1"}}]}
            for _ in range(10)
        ]
        runtime, _ = make_runtime(script, max_turns=3)
        result = runtime.run(Session(id="s1"), "死循环")

        assert result.stop_reason is StopReason.MAX_TURNS
        assert result.turns == 3
        assert "最大轮次" in result.answer

    def test_last_turn_has_no_tools(self, make_runtime):
        """最后一轮不应该给工具，否则模型还会继续调。"""
        script = [
            {"tools": [{"name": "calculator", "args": {"expression": "1+1"}}]}
            for _ in range(10)
        ]
        runtime, llm = make_runtime(script, max_turns=3)
        runtime.run(Session(id="s1"), "死循环")

        assert llm.calls[-1]["tools"] == []

    def test_turn_count_matches_llm_calls(self, make_runtime):
        script = [
            {"tools": [{"name": "calculator", "args": {"expression": "1+1"}}]}
            for _ in range(10)
        ]
        runtime, llm = make_runtime(script, max_turns=4)
        result = runtime.run(Session(id="s1"), "死循环")
        assert result.turns == len(llm.calls) == 4


class TestErrorHandling:
    """异常处理。"""

    def test_llm_failure_returns_error(self, make_runtime):
        """LLM 抛异常 -> run 结束，不向上抛。"""
        runtime, _ = make_runtime([{"raise": "网络超时"}])
        result = runtime.run(Session(id="s1"), "hi")

        assert result.stop_reason is StopReason.ERROR
        assert "网络超时" in result.error
        assert not result.ok

    def test_unknown_tool_does_not_crash(self, make_runtime):
        """模型编造工具名 -> 错误回传给模型，loop 继续。"""
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "magic", "args": {}}]},
                {"text": "抱歉，没有那个工具"},
            ]
        )
        result = runtime.run(Session(id="s1"), "用魔法")

        assert result.stop_reason is StopReason.FINAL_ANSWER
        assert result.tracer.tool_calls[0].ok is False

    def test_bad_json_arguments(self, make_runtime):
        """模型给的参数不是合法 JSON -> 标记错误并回传，不碰工具。"""
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": "{broken"}]},
                {"text": "重试"},
            ]
        )
        result = runtime.run(Session(id="s1"), "算")

        assert result.tracer.tool_calls[0].ok is False
        assert "JSON" in result.tracer.tool_calls[0].result

    def test_tool_exception_becomes_error_result(self, make_runtime, registry):
        """工具内部抛意外异常 -> 转成错误文本回给模型。"""
        from pydantic import BaseModel

        class BoomParams(BaseModel):
            pass

        def boom(*, ctx) -> str:
            raise RuntimeError("工具内部炸了")

        registry.register("boom", "会炸的工具", BoomParams, boom)

        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "boom", "args": {}}]},
                {"text": "失败了"},
            ]
        )
        result = runtime.run(Session(id="s1"), "试试")

        assert result.stop_reason is StopReason.FINAL_ANSWER
        assert result.tracer.tool_calls[0].ok is False
        assert "工具内部炸了" in result.tracer.tool_calls[0].result

    def test_invalid_params_do_not_crash(self, make_runtime):
        """参数校验失败 -> 错误回传，loop 继续。"""
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": {}}]},
                {"text": "我重试"},
            ]
        )
        result = runtime.run(Session(id="s1"), "算")
        assert result.stop_reason is StopReason.FINAL_ANSWER
        assert result.tracer.tool_calls[0].ok is False


class TestTrace:
    """工具调用 trace。"""

    def test_records_name_args_result(self, make_runtime):
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": {"expression": "3*3"}, "id": "x"}]},
                {"text": "9"},
            ]
        )
        result = runtime.run(Session(id="s1"), "算")

        record = result.tracer.tool_calls[0]
        assert record.name == "calculator"
        assert record.arguments == {"expression": "3*3"}
        assert record.result.endswith("= 9")
        assert record.call_id == "x"
        assert record.ok

    def test_records_elapsed_time(self, make_runtime):
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": {"expression": "1+1"}}]},
                {"text": "2"},
            ]
        )
        result = runtime.run(Session(id="s1"), "算")
        assert result.tracer.tool_calls[0].elapsed_ms >= 0

    def test_records_steps(self, make_runtime):
        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": {"expression": "1+1"}}]},
                {"text": "2"},
            ]
        )
        result = runtime.run(Session(id="s1"), "算")

        kinds = [s.kind for s in result.tracer.steps]
        assert "llm" in kinds
        assert "tool" in kinds
        assert "final" in kinds

    def test_trace_serializable(self, make_runtime):
        """trace 要能 JSON 序列化，才能随 session 落盘。"""
        import json

        runtime, _ = make_runtime(
            [
                {"tools": [{"name": "calculator", "args": {"expression": "1+1"}}]},
                {"text": "2"},
            ]
        )
        result = runtime.run(Session(id="s1"), "算")
        json.loads(result.tracer.to_json())

    def test_long_result_truncated_in_trace(self, make_runtime):
        from agent_harness.trace import Tracer

        tracer = Tracer(max_tool_chars=10)
        tracer.record_tool("c", "x", {}, "0123456789ABCDEF")
        assert "已截断" in tracer.tool_calls[0].result


class TestMemoryWiring:
    """memory 召回的时机与放置。"""

    def test_recall_before_first_llm_call(self, make_runtime, session_dir, registry):
        """召回发生在第一次 LLM 调用之前。"""
        from agent_harness.memory import MemoryStore

        store = MemoryStore(session_dir / "memory.json")
        store.add("用户喜欢简洁的回答", tags=["偏好"])

        from agent_harness.context import ContextBuilder, ContextConfig
        from agent_harness.runtime import AgentRuntime
        from agent_harness.session import SessionStore
        from conftest import FakeLLM

        llm = FakeLLM([{"text": "好的"}])
        runtime = AgentRuntime(
            llm=llm,
            registry=registry,
            store=SessionStore(session_dir),
            context=ContextBuilder(ContextConfig()),
            memory_provider=store,
        )
        runtime.run(Session(id="s1"), "我喜欢什么回答风格")

        first_system = llm.calls[0]["messages"][0]
        assert first_system["role"] == "system"
        assert "既有记忆" in first_system["content"]

    def test_memory_failure_does_not_break_run(self, make_runtime, session_dir, registry):
        """记忆系统挂掉不应该影响主流程。"""
        from agent_harness.context import ContextBuilder, ContextConfig
        from agent_harness.runtime import AgentRuntime
        from agent_harness.session import SessionStore
        from conftest import FakeLLM

        class BrokenMemory:
            def recall(self, **kwargs):
                raise RuntimeError("记忆挂了")

        llm = FakeLLM([{"text": "好的"}])
        runtime = AgentRuntime(
            llm=llm,
            registry=registry,
            store=SessionStore(session_dir),
            context=ContextBuilder(ContextConfig()),
            memory_provider=BrokenMemory(),
        )
        result = runtime.run(Session(id="s1"), "hi")
        assert result.stop_reason is StopReason.FINAL_ANSWER
