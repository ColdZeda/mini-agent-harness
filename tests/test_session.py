"""Session 测试：隔离、持久化、续聊。"""

from __future__ import annotations

import json

import pytest

from agent_harness.protocol import Message, Role, ToolCall
from agent_harness.session import Session, SessionError, SessionStore, new_session_id


class TestRoundTrip:
    """落盘再读回来不能丢信息。"""

    def test_empty_session(self, session_dir):
        store = SessionStore(session_dir)
        session = Session(id="s1")
        store.save(session)
        loaded = store.load("s1")
        assert loaded.id == "s1"
        assert loaded.messages == []

    def test_messages_survive(self, session_dir):
        store = SessionStore(session_dir)
        session = Session(id="s1")
        session.append(Message.user("你好"))
        session.append(Message.assistant("在"))
        store.save(session)

        loaded = store.load("s1")
        assert len(loaded.messages) == 2
        assert loaded.messages[0].content == "你好"
        assert loaded.messages[0].role is Role.USER
        assert loaded.messages[1].role is Role.ASSISTANT

    def test_tool_call_survives(self, session_dir):
        """tool_calls 与 tool_call_id 必须完整保存，否则续聊时接口会报错。"""
        store = SessionStore(session_dir)
        session = Session(id="s1")
        session.append(
            Message.assistant(
                tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "1+1"})]
            )
        )
        session.append(Message.tool("c1", "calculator", "1+1 = 2"))
        store.save(session)

        loaded = store.load("s1")
        assert loaded.messages[0].tool_calls[0].id == "c1"
        assert loaded.messages[0].tool_calls[0].arguments == {"expression": "1+1"}
        assert loaded.messages[1].tool_call_id == "c1"

    def test_reasoning_survives(self, session_dir):
        store = SessionStore(session_dir)
        session = Session(id="s1")
        session.append(Message.assistant("答", reasoning="我想了想"))
        store.save(session)
        assert store.load("s1").messages[0].reasoning == "我想了想"


class TestIsolation:
    """题目核心要求：不同窗口互不影响。"""

    def test_two_sessions_independent(self, session_dir):
        store = SessionStore(session_dir)
        w1 = Session(id="window1")
        w2 = Session(id="window2")

        w1.append(Message.user("查天气"))
        w2.append(Message.user("写周报"))
        store.save(w1)
        store.save(w2)

        assert store.load("window1").messages[0].content == "查天气"
        assert store.load("window2").messages[0].content == "写周报"

    def test_writing_one_does_not_affect_other(self, session_dir):
        store = SessionStore(session_dir)
        w1 = Session(id="window1")
        w2 = Session(id="window2")
        w2.append(Message.user("原始"))
        store.save(w2)

        w1.append(Message.user("新增"))
        store.save(w1)

        assert len(store.load("window2").messages) == 1

    def test_separate_files(self, session_dir):
        store = SessionStore(session_dir)
        store.save(Session(id="a"))
        store.save(Session(id="b"))
        assert (session_dir / "a.json").is_file()
        assert (session_dir / "b.json").is_file()


class TestResume:
    """续聊：重开同一个 id 能接着聊。"""

    def test_load_or_create_new(self, session_dir):
        store = SessionStore(session_dir)
        session = store.load_or_create("fresh")
        assert session.id == "fresh"
        assert session.messages == []

    def test_load_or_create_existing(self, session_dir):
        store = SessionStore(session_dir)
        session = store.load_or_create("existing")
        session.append(Message.user("之前聊过"))
        store.save(session)

        resumed = store.load_or_create("existing")
        assert len(resumed.messages) == 1
        assert resumed.messages[0].content == "之前聊过"

    def test_resume_across_store_instances(self, session_dir):
        """模拟进程重启：换一个 store 对象也能读到。"""
        SessionStore(session_dir).save(
            Session(id="s1", messages=[Message.user("重启前")])
        )
        resumed = SessionStore(session_dir).load("s1")
        assert resumed.messages[0].content == "重启前"

    def test_runtime_persists_after_run(self, make_runtime, session_dir):
        """run 结束后 session 应该已经落盘。"""
        from agent_harness.session import SessionStore

        runtime, _ = make_runtime([{"text": "好的"}])
        session = runtime.store.load_or_create("persist")
        runtime.run(session, "记住这句话")

        reloaded = SessionStore(session_dir).load("persist")
        assert any(m.content == "记住这句话" for m in reloaded.messages)


class TestErrors:
    def test_load_missing_raises(self, session_dir):
        store = SessionStore(session_dir)
        with pytest.raises(SessionError) as exc:
            store.load("nope")
        assert "不存在" in str(exc.value)

    def test_corrupt_json_raises(self, session_dir):
        store = SessionStore(session_dir)
        (session_dir / "bad.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(SessionError) as exc:
            store.load("bad")
        assert "JSON" in str(exc.value)

    def test_missing_field_raises(self, session_dir):
        store = SessionStore(session_dir)
        (session_dir / "broken.json").write_text("{}", encoding="utf-8")
        with pytest.raises(SessionError):
            store.load("broken")

    @pytest.mark.parametrize("bad_id", ["../escape", "a/b", "", "x" * 100, "有中文"])
    def test_illegal_id_rejected(self, session_dir, bad_id):
        """session id 会被拼进文件路径，必须拦掉路径穿越。"""
        store = SessionStore(session_dir)
        with pytest.raises(SessionError):
            store.load(bad_id)


class TestListAndDelete:
    def test_list_ids(self, session_dir):
        store = SessionStore(session_dir)
        store.save(Session(id="b"))
        store.save(Session(id="a"))
        assert store.list_ids() == ["a", "b"]

    def test_list_empty_dir(self, tmp_path):
        assert SessionStore(tmp_path / "nothing").list_ids() == []

    def test_delete(self, session_dir):
        store = SessionStore(session_dir)
        store.save(Session(id="x"))
        store.delete("x")
        assert not store.exists("x")

    def test_delete_missing_is_noop(self, session_dir):
        SessionStore(session_dir).delete("ghost")


class TestNewSessionId:
    def test_unique(self):
        ids = {new_session_id() for _ in range(50)}
        assert len(ids) == 50

    def test_is_safe_for_filename(self, session_dir):
        """生成的 id 必须能通过 store 的合法性检查。"""
        store = SessionStore(session_dir)
        sid = new_session_id()
        store.save(Session(id=sid))
        assert store.exists(sid)


class TestAtomicWrite:
    def test_no_tmp_file_left(self, session_dir):
        store = SessionStore(session_dir)
        store.save(Session(id="s1"))
        assert list(session_dir.glob("*.tmp")) == []

    def test_overwrite_keeps_latest(self, session_dir):
        store = SessionStore(session_dir)
        session = Session(id="s1")
        session.append(Message.user("第一版"))
        store.save(session)

        session.append(Message.user("第二版"))
        store.save(session)

        assert len(store.load("s1").messages) == 2

    def test_file_is_valid_json(self, session_dir):
        store = SessionStore(session_dir)
        store.save(Session(id="s1", messages=[Message.user("x")]))
        data = json.loads((session_dir / "s1.json").read_text(encoding="utf-8"))
        assert data["id"] == "s1"
        assert len(data["messages"]) == 1
