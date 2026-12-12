"""Trace 测试：记录工具调用与 loop 步骤。"""

from __future__ import annotations

import json

from agent_harness.trace import Tracer, timed


class TestToolTrace:
    def test_record(self):
        tracer = Tracer()
        tracer.record_tool("c1", "calculator", {"expression": "1+1"}, "2")
        assert len(tracer.tool_calls) == 1
        assert tracer.tool_calls[0].name == "calculator"
        assert tracer.tool_calls[0].ok

    def test_record_error(self):
        tracer = Tracer()
        tracer.record_tool("c1", "x", {}, "炸了", ok=False, error="炸了")
        assert not tracer.tool_calls[0].ok
        assert tracer.tool_calls[0].error == "炸了"

    def test_arguments_copied(self):
        """记录下来的参数不能被外部后续修改影响。"""
        tracer = Tracer()
        args = {"a": 1}
        tracer.record_tool("c", "x", args, "r")
        args["a"] = 2
        assert tracer.tool_calls[0].arguments == {"a": 1}

    def test_long_result_truncated(self):
        tracer = Tracer(max_tool_chars=5)
        tracer.record_tool("c", "x", {}, "0123456789")
        assert "已截断" in tracer.tool_calls[0].result
        assert len(tracer.tool_calls[0].result) < 20

    def test_short_result_untouched(self):
        tracer = Tracer(max_tool_chars=100)
        tracer.record_tool("c", "x", {}, "short")
        assert tracer.tool_calls[0].result == "short"


class TestStepTrace:
    def test_record_step(self):
        tracer = Tracer()
        tracer.record_step(1, "llm", "模型要调工具", 12.5)
        assert len(tracer.steps) == 1
        assert tracer.steps[0].kind == "llm"
        assert tracer.steps[0].elapsed_ms == 12.5


class TestExport:
    def test_to_dict(self):
        tracer = Tracer()
        tracer.record_tool("c", "x", {}, "r")
        tracer.record_step(1, "tool", "x")
        data = tracer.to_dict()
        assert "tool_calls" in data
        assert "steps" in data
        assert data["tool_calls"][0]["name"] == "x"

    def test_to_json(self):
        tracer = Tracer()
        tracer.record_tool("c", "x", {}, "r")
        parsed = json.loads(tracer.to_json())
        assert parsed["tool_calls"][0]["call_id"] == "c"

    def test_summary(self):
        tracer = Tracer()
        tracer.record_tool("c", "x", {}, "r")
        tracer.record_tool("c2", "y", {}, "炸了", ok=False)
        summary = tracer.summary()
        assert "2 次" in summary
        assert "失败 1" in summary


class TestTimed:
    def test_measures_elapsed(self):
        with timed() as clock:
            total = sum(range(1000))
        assert total == 499500
        assert clock.elapsed_ms >= 0
