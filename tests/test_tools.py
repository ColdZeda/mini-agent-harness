"""工具层测试：注册、schema 导出、参数校验、各工具行为。"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from agent_harness.protocol import ToolCall
from agent_harness.tools import ToolError, ToolRegistry


class EchoParams(BaseModel):
    text: str


def echo(text: str, *, ctx) -> str:
    return f"echo:{text}"


class TestRegistry:
    """注册机制。"""

    def test_register_and_get(self):
        reg = ToolRegistry()
        reg.register("echo", "回显", EchoParams, echo)
        assert "echo" in reg
        assert reg.get("echo") is not None
        assert reg.names == ["echo"]

    def test_duplicate_registration_raises(self):
        reg = ToolRegistry()
        reg.register("echo", "回显", EchoParams, echo)
        with pytest.raises(ValueError):
            reg.register("echo", "回显", EchoParams, echo)

    def test_to_wire_shape(self):
        """导出给接口的格式必须含 name / description / parameters。"""
        reg = ToolRegistry()
        reg.register("echo", "回显工具", EchoParams, echo)
        wire = reg.to_wire()
        assert len(wire) == 1
        assert wire[0]["type"] == "function"
        fn = wire[0]["function"]
        assert fn["name"] == "echo"
        assert fn["description"] == "回显工具"
        assert fn["parameters"]["properties"]["text"]["type"] == "string"
        assert fn["parameters"]["required"] == ["text"]

    def test_unknown_tool_raises_tool_error(self, registry, tool_ctx):
        """未注册的名字要变成可恢复的 ToolError，而不是 KeyError。"""
        with pytest.raises(ToolError) as exc:
            registry.dispatch("nope", {}, tool_ctx)
        assert "未知工具" in str(exc.value)


class TestValidation:
    """参数校验。"""

    def test_missing_required_field(self, registry, tool_ctx):
        """calculator 缺 expression 应该被 pydantic 拦下。"""
        with pytest.raises(ToolError) as exc:
            registry.dispatch("calculator", {}, tool_ctx)
        assert "参数校验失败" in str(exc.value)

    def test_wrong_type(self, registry, tool_ctx):
        """top_k 传字符串应该被拦下。"""
        with pytest.raises(ToolError):
            registry.dispatch("search", {"query": "agent", "top_k": "abc"}, tool_ctx)

    def test_out_of_range(self, registry, tool_ctx):
        """top_k 超出 ge/le 范围应该被拦下。"""
        with pytest.raises(ToolError):
            registry.dispatch("search", {"query": "agent", "top_k": 99}, tool_ctx)


class TestCalculator:
    def test_basic(self, registry, tool_ctx):
        result = registry.dispatch("calculator", {"expression": "1 + 2 * 3"}, tool_ctx)
        assert result == "1 + 2 * 3 = 7"

    def test_parentheses(self, registry, tool_ctx):
        result = registry.dispatch("calculator", {"expression": "(1 + 2) * 3"}, tool_ctx)
        assert result.endswith("= 9")

    def test_float_becomes_int(self, registry, tool_ctx):
        result = registry.dispatch("calculator", {"expression": "4 / 2"}, tool_ctx)
        assert result.endswith("= 2")

    def test_division_by_zero(self, registry, tool_ctx):
        with pytest.raises(ToolError) as exc:
            registry.dispatch("calculator", {"expression": "1 / 0"}, tool_ctx)
        assert "除数不能为 0" in str(exc.value)

    def test_no_eval_injection(self, registry, tool_ctx):
        """不能执行任意代码：函数调用必须被拒绝。"""
        with pytest.raises(ToolError):
            registry.dispatch("calculator", {"expression": "__import__('os').system('echo hi')"}, tool_ctx)

    def test_rejects_attribute_access(self, registry, tool_ctx):
        with pytest.raises(ToolError):
            registry.dispatch("calculator", {"expression": "().__class__"}, tool_ctx)

    def test_rejects_huge_exponent(self, registry, tool_ctx):
        """防止 9**9**9 把进程算死。"""
        with pytest.raises(ToolError) as exc:
            registry.dispatch("calculator", {"expression": "9 ** 999"}, tool_ctx)
        assert "指数过大" in str(exc.value)

    def test_syntax_error(self, registry, tool_ctx):
        with pytest.raises(ToolError) as exc:
            registry.dispatch("calculator", {"expression": "1 +"}, tool_ctx)
        assert "语法错误" in str(exc.value)


class TestWeather:
    def test_known_city(self, registry, tool_ctx):
        result = registry.dispatch("weather", {"city": "北京"}, tool_ctx)
        assert "北京" in result
        assert "晴" in result

    def test_unknown_city_does_not_invent(self, registry, tool_ctx):
        """不认识的城市要说没有，不能编。"""
        result = registry.dispatch("weather", {"city": "亚特兰蒂斯"}, tool_ctx)
        assert "暂无" in result

    def test_strips_city_suffix(self, registry, tool_ctx):
        result = registry.dispatch("weather", {"city": "北京市"}, tool_ctx)
        assert "北京" in result


class TestSearch:
    def test_hit(self, registry, tool_ctx):
        result = registry.dispatch("search", {"query": "session 隔离"}, tool_ctx)
        assert "命中" in result

    def test_miss(self, registry, tool_ctx):
        result = registry.dispatch("search", {"query": "量子引力"}, tool_ctx)
        assert "没有找到" in result

    def test_top_k_respected(self, registry, tool_ctx):
        result = registry.dispatch("search", {"query": "agent", "top_k": 1}, tool_ctx)
        assert result.count("相关度") == 1


class TestTodo:
    """todo 必须按 session 隔离。"""

    def test_add_and_list(self, registry, tool_ctx):
        registry.dispatch("todo", {"action": "add", "text": "买牛奶"}, tool_ctx)
        result = registry.dispatch("todo", {"action": "list"}, tool_ctx)
        assert "买牛奶" in result
        assert "未完成 1 条" in result

    def test_empty_list(self, registry, tool_ctx):
        result = registry.dispatch("todo", {"action": "list"}, tool_ctx)
        assert "没有待办" in result

    def test_done(self, registry, tool_ctx):
        registry.dispatch("todo", {"action": "add", "text": "写周报"}, tool_ctx)
        registry.dispatch("todo", {"action": "done", "todo_id": 1}, tool_ctx)
        result = registry.dispatch("todo", {"action": "list"}, tool_ctx)
        assert "[x]" in result
        assert "未完成 0 条" in result

    def test_remove(self, registry, tool_ctx):
        registry.dispatch("todo", {"action": "add", "text": "删掉我"}, tool_ctx)
        registry.dispatch("todo", {"action": "remove", "todo_id": 1}, tool_ctx)
        result = registry.dispatch("todo", {"action": "list"}, tool_ctx)
        assert "没有待办" in result

    def test_add_without_text_raises(self, registry, tool_ctx):
        with pytest.raises(ToolError):
            registry.dispatch("todo", {"action": "add"}, tool_ctx)

    def test_done_without_id_raises(self, registry, tool_ctx):
        with pytest.raises(ToolError):
            registry.dispatch("todo", {"action": "done"}, tool_ctx)

    def test_unknown_id_raises(self, registry, tool_ctx):
        with pytest.raises(ToolError) as exc:
            registry.dispatch("todo", {"action": "done", "todo_id": 42}, tool_ctx)
        assert "没有编号" in str(exc.value)

    def test_session_isolation(self, registry, tool_ctx):
        """核心要求：不同 session 的待办互不可见。"""
        from agent_harness.tools import ToolContext
        from agent_harness.trace import Tracer

        registry.dispatch("todo", {"action": "add", "text": "窗口1的事"}, tool_ctx)

        other = ToolContext(session_id="other-session", tracer=Tracer())
        result = registry.dispatch("todo", {"action": "list"}, other)
        assert "窗口1的事" not in result
        assert "没有待办" in result

    def test_ids_increment(self, registry, tool_ctx):
        registry.dispatch("todo", {"action": "add", "text": "第一件"}, tool_ctx)
        result = registry.dispatch("todo", {"action": "add", "text": "第二件"}, tool_ctx)
        assert "#2" in result


class TestReadDocs:
    def test_read_existing(self, registry, tool_ctx, session_dir):
        (session_dir / "note.md").write_text("这是文档内容", encoding="utf-8")
        result = registry.dispatch("read_docs", {"path": "note.md"}, tool_ctx)
        assert "这是文档内容" in result

    def test_missing_file_lists_available(self, registry, tool_ctx, session_dir):
        (session_dir / "note.md").write_text("x", encoding="utf-8")
        result = registry.dispatch("read_docs", {"path": "nope.md"}, tool_ctx)
        assert "没有找到" in result
        assert "note.md" in result

    def test_path_traversal_blocked(self, registry, tool_ctx):
        """不能通过 ../ 读到 docs 之外的文件。"""
        with pytest.raises(ToolError) as exc:
            registry.dispatch("read_docs", {"path": "../../../exam.txt"}, tool_ctx)
        assert "超出" in str(exc.value)


class TestToolCallParse:
    """ToolCall.from_raw 对非法 JSON 的处理。"""

    def test_valid_json(self):
        call = ToolCall.from_raw("c1", "calculator", "{\"expr\": 1}")
        assert call.arguments == {"expr": 1}
        assert not call.has_parse_error

    def test_invalid_json_marks_error(self):
        call = ToolCall.from_raw("c1", "calculator", "{not json")
        assert call.has_parse_error

    def test_non_object_json_marks_error(self):
        call = ToolCall.from_raw("c1", "calculator", "[1,2,3]")
        assert call.has_parse_error

    def test_empty_arguments_ok(self):
        call = ToolCall.from_raw("c1", "todo", "")
        assert call.arguments == {}
        assert not call.has_parse_error
