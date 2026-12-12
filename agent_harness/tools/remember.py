"""remember：把一条长期记忆写进 MemoryStore。

记忆的写入必须由模型显式决定（而不是自动抽取），因为写入有副作用：
模型知道自己记了什么，用户也能在 trace 里看到。

注入方式与 todo / read_docs 一致：``configure(memory_store)``。
memory 为 None 时工具仍然注册（schema 可见），但调用时抛 ToolError ——
这样模型能看到有这个能力，却拿不到一个假装能用的工具。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .base import ToolContext, ToolError

_STATE: dict[str, Any] = {"memory": None}


def configure(memory_store: Any | None) -> None:
    """注入 MemoryStore；传 None 表示记忆未启用。"""
    _STATE["memory"] = memory_store


class RememberParams(BaseModel):
    """remember 的参数。"""

    text: str = Field(
        ...,
        description="要记住的事实，例如「用户住在广州」。只记稳定事实，不要记一次性任务",
        min_length=1,
        max_length=200,
    )
    tags: list[str] = Field(
        default_factory=list,
        description="分类标签，最多 5 个，例如 [\"偏好\", \"工作\"]",
        max_length=5,
    )


def remember(text: str, tags: list[str], *, ctx: ToolContext) -> str:
    """写入一条长期记忆。"""
    memory = _STATE["memory"]
    if memory is None:
        raise ToolError("记忆未启用")

    item = memory.add(text, tags=tags, source_session=ctx.session_id)
    return f"已记住：{item.text}"


NAME = "remember"
DESCRIPTION = "记住关于用户的稳定事实（名字、偏好、长期目标）。一次性任务不要用它。"
PARAMS = RememberParams
