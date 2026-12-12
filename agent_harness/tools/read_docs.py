"""read_docs：读取本地文档片段。

限制在 docs/ 目录内，防止模型构造 ../ 路径读到项目外的文件。
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

from .base import ToolContext, ToolError

_ROOT = Path("docs")
_MAX_CHARS = 4000


def configure(root: str | os.PathLike[str]) -> None:
    """设置文档根目录。"""
    global _ROOT
    _ROOT = Path(root)


class ReadDocsParams(BaseModel):
    """read_docs 的参数。"""

    path: str = Field(
        ...,
        description="相对于 docs/ 的文件路径，例如 architecture.md",
        min_length=1,
        max_length=200,
    )


def read_docs(path: str, *, ctx: ToolContext) -> str:
    """读取 docs 下的一个文件。"""
    root = _ROOT.resolve()
    target = (root / path).resolve()

    # 越界检查：解析后必须仍在 root 之内
    if root != target and root not in target.parents:
        raise ToolError(f"路径超出 docs/ 目录：{path}")

    if not target.is_file():
        available = sorted(p.name for p in root.glob("*.md")) if root.is_dir() else []
        hint = "、".join(available) or "（docs/ 下没有 md 文件）"
        return f"没有找到 {path}。可用文档：{hint}"

    text = target.read_text(encoding="utf-8", errors="replace")
    if len(text) > _MAX_CHARS:
        return text[:_MAX_CHARS] + f"\n…（内容过长，已截断到 {_MAX_CHARS} 字符）"
    return text


NAME = "read_docs"
DESCRIPTION = "读取 docs/ 目录下的本地文档。问项目文档内容时用它。"
PARAMS = ReadDocsParams
