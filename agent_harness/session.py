"""Session：隔离与持久化。

一个 session 是一条独立的对话线。窗口 1 和窗口 2 各自一个 session id，
消息、todo 数据、trace 全部按 id 分开存放，所以：

- 两个窗口同时开也不会互相看到对方的消息
- 进程退出后重开同一个 id，能接着上次聊

持久化用 JSON：每个 session 一个文件，文件名是 id。
写入走「临时文件 + 原子替换」，避免写到一半被中断时损坏已有数据。
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .protocol import Message, Role, ToolCall

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class SessionError(Exception):
    """session 读写错误。"""

    pass


def new_session_id() -> str:
    """生成一个可读且唯一的 id。"""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"s-{stamp}-{uuid.uuid4().hex[:6]}"


@dataclass(slots=True)
class Session:
    """一条独立的对话线。"""

    id: str
    messages: list[Message] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)

    def append(self, message: Message) -> None:
        self.messages.append(message)
        self.updated_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "meta": self.meta,
            "messages": [_message_to_dict(m) for m in self.messages],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Session:
        try:
            return cls(
                id=data["id"],
                messages=[_message_from_dict(m) for m in data.get("messages", [])],
                created_at=float(data.get("created_at", time.time())),
                updated_at=float(data.get("updated_at", time.time())),
                meta=dict(data.get("meta", {})),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SessionError(f"session 数据损坏：{exc}") from exc


def _message_to_dict(message: Message) -> dict[str, Any]:
    """落盘格式 = Message 的字段（asdict 递归处理嵌套的 ToolCall）。

    这里没有显式列出字段，是刻意选择：Message 加字段时落盘格式自动跟着变。
    代价是耦合——如果某个字段是「只用于运行时」的，得记得它会进文件。

    隐式前提（别破坏）：``Role(str, Enum)`` 必须是 str 子类。
    asdict 原样返回 Role 成员，只有因为它是 str 子类，json.dumps 才能取到
    底层字符串。改成 ``class Role(Enum)`` 会让落盘直接 TypeError。
    """
    return asdict(message)


def _message_from_dict(data: dict[str, Any]) -> Message:
    """反序列化。

    ``Role(...)`` 不能省成 ``Message(**data)``：JSON 读回来 role 是 str，
    构造时不会报错，一路到 ``to_wire()`` 里的 ``self.role.value`` 才
    AttributeError —— 错误会推迟到下一轮请求才爆。
    """
    return Message(
        role=Role(data["role"]),
        content=data.get("content", ""),
        tool_call_id=data.get("tool_call_id"),
        name=data.get("name"),
        reasoning=data.get("reasoning", ""),
        tool_calls=[ToolCall(**c) for c in data.get("tool_calls", [])],
    )


class SessionStore:
    """session 的文件存储。

    目录结构：``<root>/<session_id>.json``。
    """

    def __init__(self, root: str | os.PathLike[str] = ".sessions") -> None:
        self.root = Path(root)

    def _path(self, session_id: str) -> Path:
        if not _SAFE_ID.match(session_id):
            raise SessionError(f"非法 session id：{session_id!r}（只允许字母数字 _ . -）")
        return self.root / f"{session_id}.json"

    def exists(self, session_id: str) -> bool:
        return self._path(session_id).is_file()

    def load(self, session_id: str) -> Session:
        path = self._path(session_id)
        if not path.is_file():
            raise SessionError(f"session {session_id!r} 不存在")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SessionError(f"session {session_id!r} 不是合法 JSON：{exc}") from exc
        return Session.from_dict(data)

    def save(self, session: Session) -> Path:
        path = self._path(session.id)
        path.parent.mkdir(parents=True, exist_ok=True)

        # 先写临时文件再 replace，避免中途失败损坏已有 session
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(session.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, path)
        return path

    def load_or_create(self, session_id: str) -> Session:
        """续聊用：存在就接着聊，不存在就开新的。"""
        if self.exists(session_id):
            return self.load(session_id)
        return Session(id=session_id)

    def list_ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.stem for p in self.root.glob("*.json"))

    def delete(self, session_id: str) -> None:
        path = self._path(session_id)
        if path.is_file():
            path.unlink()
