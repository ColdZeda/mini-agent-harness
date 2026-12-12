"""跨层“接线”测试：单元测试盖不到、但真机一跑就会出事的地方。

已有测试都在测单层（builder 自己的压缩逻辑、store 自己的读写），
但下面这三件事发生在**层与层之间**，之前的 175 条一条都没碰：

- 压缩是否真的被 runtime 挂上了（``_maybe_compress``）
- CLI 的 ``/switch`` 打错 id 时会不会静默建一个空窗口（C6）
- ``build_runtime`` 能不能把 6 个工具和 memory 装到同一个 runtime 上
"""

from __future__ import annotations

import pytest

from agent_harness.protocol import Message
from agent_harness.session import Session, SessionStore


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    """不让开发机上的 .env 影响断言。"""
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: None)


# ----------------------------------------------------------------------
# 压缩挂载：builder 有测试，但“runtime 有没有调它”没人测
# ----------------------------------------------------------------------


def test_run_compresses_long_history(make_runtime, session_dir):
    runtime, _ = make_runtime([{"text": "好的"}], max_messages=8, keep_recent=4)

    session = Session(id="long")
    for index in range(10):
        session.append(Message.user(f"旧问题{index}"))
        session.append(Message.assistant(f"旧回答{index}"))
    before = len(session.messages)

    result = runtime.run(session, "新问题")

    assert result.compressed > 0, "历史远超 max_messages，必须触发压缩"
    assert len(session.messages) < before + 1, "压缩后总条数应该下降"
    # 压缩说明放在最前面，本轮问题和答案都还在
    assert session.messages[0].role.value == "system"
    assert any(m.content == "新问题" for m in session.messages)
    assert any(m.content == "好的" for m in session.messages)


# ----------------------------------------------------------------------
# CLI：/switch 打错 id 不能静默新建空 session（C6）
# ----------------------------------------------------------------------


def test_switch_to_missing_session_does_not_create_one(tmp_path, monkeypatch, capsys):
    from agent_harness import cli

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AGENT_SESSION_DIR", str(tmp_path))

    answers = iter(["/list", "/switch nope", "/exit"])
    monkeypatch.setattr("builtins.input", lambda *a, **k: next(answers))

    assert cli.main([]) == 0

    out = capsys.readouterr().out
    assert "还没有保存过 session" in out
    assert "切换失败" in out
    assert "已切换到 nope" not in out
    # 关键：没留下垃圾 session
    assert SessionStore(tmp_path).list_ids() == []


def test_build_runtime_assembles_everything(tmp_path, monkeypatch):
    from agent_harness import cli
    from agent_harness.config import Config

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AGENT_SESSION_DIR", str(tmp_path))

    config = Config.from_env()
    runtime = cli.build_runtime(config)

    assert runtime.registry.names == [
        "calculator",
        "read_docs",
        "remember",
        "search",
        "todo",
        "weather",
    ]
    assert runtime.memory_provider is not None
    assert runtime.store.list_ids() == []
