"""todo：待办清单。题目点名必做的工具。

按 session 隔离：数据存在 ``ctx.session_id`` 对应的命名空间里，
所以窗口 1 记的待办，窗口 2 看不到。session_id 来自 runtime 注入的 ctx，
不是模型传进来的参数 —— 模型无法伪造，也就无法读写别的窗口。

存储位置：``<session_dir>/data/todos/<session_id>.json``。
单独放 ``data/`` 子目录，而不是和 session 文件混在一起——否则
``SessionStore.list_ids()`` 的 ``glob("*.json")`` 会把待办文件也当成
一个 session 列出来（``/list`` 里会冒出 ``w1.todo`` 这种假窗口）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .base import ToolContext, ToolError

# 由 build_default_registry 注入；工具本身不读环境变量
_STATE: dict[str, Any] = {"root": Path(".sessions")}


def configure(root: str | os.PathLike[str]) -> None:
    """设置 todo 数据的存放根目录。"""
    _STATE["root"] = Path(root)


def _path(session_id: str) -> Path:
    return Path(_STATE["root"]) / "todos" / f"{session_id}.json"


def _load(session_id: str) -> list[dict[str, Any]]:
    path = _path(session_id)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ToolError(f"待办数据损坏：{exc}") from None
    if not isinstance(data, list):
        raise ToolError("待办数据格式错误")
    return data


def _save(session_id: str, items: list[dict[str, Any]]) -> None:
    path = _path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _next_id(items: list[dict[str, Any]]) -> int:
    return max((int(item.get("id", 0)) for item in items), default=0) + 1


class TodoParams(BaseModel):
    """todo 的参数。"""

    action: Literal["add", "list", "done", "remove"] = Field(
        ...,
        description="add 新增；list 列出；done 标记完成；remove 删除",
    )
    text: str | None = Field(None, description="add 时必填：待办内容", max_length=200)
    todo_id: int | None = Field(None, description="done / remove 时必填：待办编号", ge=1)


def todo(
    action: str,
    text: str | None,
    todo_id: int | None,
    *,
    ctx: ToolContext,
) -> str:
    """对待办清单做增删改查。"""
    session_id = ctx.session_id
    items = _load(session_id)

    if action == "add":
        if not text or not text.strip():
            raise ToolError("add 需要提供 text（待办内容）")
        entry = {"id": _next_id(items), "text": text.strip(), "done": False}
        items.append(entry)
        _save(session_id, items)
        new_id = entry["id"]
        new_text = entry["text"]
        return f"已添加待办 #{new_id}：{new_text}"

    if action == "list":
        if not items:
            return "当前没有待办。"
        lines = [f"当前共 {len(items)} 条待办："]
        for item in items:
            mark = "x" if item.get("done") else " "
            item_id = item["id"]
            item_text = item["text"]
            lines.append(f"  [{mark}] #{item_id} {item_text}")
        pending = sum(1 for item in items if not item.get("done"))
        lines.append(f"未完成 {pending} 条。")
        return "\n".join(lines)

    if action in ("done", "remove"):
        if todo_id is None:
            raise ToolError(f"{action} 需要提供 todo_id（待办编号）")
        for index, item in enumerate(items):
            if int(item.get("id", 0)) == todo_id:
                item_text = item["text"]
                if action == "done":
                    item["done"] = True
                    _save(session_id, items)
                    return f"已标记完成：#{todo_id} {item_text}"
                items.pop(index)
                _save(session_id, items)
                return f"已删除：#{todo_id} {item_text}"
        raise ToolError(f"没有编号为 {todo_id} 的待办。可以用 list 查看现有编号。")

    raise ToolError(f"未知 action：{action}")


NAME = "todo"
DESCRIPTION = "管理当前会话的待办清单：新增、列出、标记完成、删除。记待办时用它。"
PARAMS = TodoParams
