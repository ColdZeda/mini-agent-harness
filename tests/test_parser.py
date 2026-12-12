"""解析器测试：提取思考过程、工具调用、最终答案。"""

from __future__ import annotations

import pytest

from agent_harness.llm import ParseError, RawCompletion, parse_completion


def raw(content="", tool_calls=None, finish_reason="stop", reasoning=""):
    return RawCompletion(
        content=content,
        tool_calls=tool_calls or [],
        finish_reason=finish_reason,
        reasoning=reasoning,
    )


class TestFinalAnswer:
    """提取最终答案。"""

    def test_plain_text(self):
        parsed = parse_completion(raw(content="你好"))
        assert parsed.text == "你好"
        assert not parsed.wants_tools

    def test_empty_content(self):
        parsed = parse_completion(raw(content=""))
        assert parsed.text == ""
        assert not parsed.wants_tools

    def test_finish_reason_preserved(self):
        parsed = parse_completion(raw(content="x", finish_reason="length"))
        assert parsed.raw_finish_reason == "length"


class TestToolCalls:
    """提取工具调用。"""

    def test_single_call(self):
        parsed = parse_completion(
            raw(
                tool_calls=[{"id": "c1", "name": "calculator", "arguments": "{\"expression\": \"1+1\"}"}],
                finish_reason="tool_calls",
            )
        )
        assert parsed.wants_tools
        assert len(parsed.tool_calls) == 1
        assert parsed.tool_calls[0].name == "calculator"
        assert parsed.tool_calls[0].arguments == {"expression": "1+1"}

    def test_multiple_calls(self):
        parsed = parse_completion(
            raw(
                tool_calls=[
                    {"id": "a", "name": "weather", "arguments": "{\"city\": \"北京\"}"},
                    {"id": "b", "name": "todo", "arguments": "{\"action\": \"list\"}"},
                ]
            )
        )
        assert len(parsed.tool_calls) == 2
        assert [c.name for c in parsed.tool_calls] == ["weather", "todo"]

    def test_missing_id_gets_placeholder(self):
        """有些供应商不返回 id，补一个可追踪的占位。"""
        parsed = parse_completion(
            raw(tool_calls=[{"name": "calculator", "arguments": "{}"}])
        )
        assert parsed.tool_calls[0].id == "call_0"

    def test_empty_arguments_string(self):
        parsed = parse_completion(
            raw(tool_calls=[{"id": "c", "name": "todo", "arguments": ""}])
        )
        assert parsed.tool_calls[0].arguments == {}

    def test_broken_json_marked_not_raised(self):
        """非法 JSON 不抛异常，标记在 ToolCall 上交给 runtime 处理。"""
        parsed = parse_completion(
            raw(tool_calls=[{"id": "c", "name": "calculator", "arguments": "{oops"}])
        )
        assert parsed.tool_calls[0].has_parse_error

    def test_missing_name_raises(self):
        """没有函数名的 tool_call 属于结构异常，应该抛。"""
        with pytest.raises(ParseError):
            parse_completion(raw(tool_calls=[{"id": "c", "name": "", "arguments": "{}"}]))


class TestReasoning:
    """提取思考过程。"""

    def test_reasoning_extracted(self):
        parsed = parse_completion(raw(content="答", reasoning="我先查了天气"))
        assert parsed.reasoning == "我先查了天气"

    def test_reasoning_empty_by_default(self):
        parsed = parse_completion(raw(content="答"))
        assert parsed.reasoning == ""


class TestMixed:
    """模型可能同时给文字和工具调用。"""

    def test_text_and_tools_both_kept(self):
        parsed = parse_completion(
            raw(
                content="我先算一下",
                tool_calls=[{"id": "c", "name": "calculator", "arguments": "{\"expression\": \"1+1\"}"}],
            )
        )
        assert parsed.text == "我先算一下"
        assert parsed.wants_tools
