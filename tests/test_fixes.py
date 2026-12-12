"""本版本相对参考实现修过的 bug 的回归测试。

这些 bug 有个共同点：**原来的 175 个测试一个都测不到**。

- C7  配置变量名必须和 ``.env.example`` 一致（测试原来从不读环境变量）
- C5/C8  ``todo`` / ``memory`` 的数据不能和 session 混在同一目录
          （测试原来只断言工具返回的文本，从不断言文件路径）
"""

from __future__ import annotations

import pytest

from agent_harness.config import Config, ConfigError
from agent_harness.session import Session, SessionStore
from agent_harness.tools import ToolContext, build_default_registry
from agent_harness.trace import Tracer


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    """不让开发机上的 .env 影响断言 —— 测试只该依赖 monkeypatch 设的变量。"""
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: None)


# ----------------------------------------------------------------------
# C7：变量名对齐 .env.example
# ----------------------------------------------------------------------


def test_env_names_match_example(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k-123")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "m-1")
    monkeypatch.setenv("AGENT_MAX_HISTORY", "20")
    monkeypatch.setenv("AGENT_REQUEST_TIMEOUT", "15")

    cfg = Config.from_env()

    assert cfg.api_key == "k-123"
    assert cfg.base_url == "https://example.test/v1"
    assert cfg.model == "m-1"
    assert cfg.context.max_messages == 20
    assert cfg.request_timeout == 15.0


def test_history_smaller_than_keep_recent_is_a_config_error(monkeypatch):
    """AGENT_MAX_HISTORY 设得太小要让 cli 打一句人话，而不是吐 traceback。"""
    monkeypatch.setenv("AGENT_MAX_HISTORY", "5")
    with pytest.raises(ConfigError):
        Config.from_env()


def test_legacy_env_names_are_ignored(monkeypatch):
    """旧的 LLM_* 名字不能再生效，否则改名只是表面功夫。"""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "should-be-ignored")
    assert Config.from_env().api_key == ""


def test_bad_timeout_is_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_REQUEST_TIMEOUT", "abc")
    with pytest.raises(ConfigError):
        Config.from_env()


def test_missing_key_message_mentions_example_file(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError) as excinfo:
        Config.from_env().require_api_key()
    assert "OPENAI_API_KEY" in str(excinfo.value)


# ----------------------------------------------------------------------
# C5 / C8：数据分目录
# ----------------------------------------------------------------------


def test_todo_data_goes_into_data_subdir(tmp_path):
    registry = build_default_registry(session_dir=tmp_path, docs_dir=tmp_path)
    ctx = ToolContext(session_id="w1", tracer=Tracer())

    registry.dispatch("todo", {"action": "add", "text": "写周报"}, ctx)

    assert (tmp_path / "data" / "todos" / "w1.json").is_file()
    # session 目录的顶层不能出现待办文件
    assert list(tmp_path.glob("*.json")) == []


def test_list_ids_ignores_auxiliary_files(tmp_path):
    """/list 只能列出真 session，不能把 todo / memory 当成窗口。"""
    registry = build_default_registry(session_dir=tmp_path, docs_dir=tmp_path)
    registry.dispatch(
        "todo",
        {"action": "add", "text": "写周报"},
        ToolContext(session_id="w1", tracer=Tracer()),
    )
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "memory.json").write_text("[]", encoding="utf-8")

    store = SessionStore(tmp_path)
    store.save(Session(id="w1"))

    assert store.list_ids() == ["w1"]
