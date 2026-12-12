"""内置工具组装：把六个工具注册进一个 registry。"""

from __future__ import annotations

from pathlib import Path

from . import calculator, read_docs, remember, search, todo, weather
from .registry import ToolRegistry

_MODULES = (calculator, search, todo, weather, read_docs, remember)


def build_default_registry(
    *,
    session_dir: str | Path = ".sessions",
    docs_dir: str | Path = "docs",
    memory: object | None = None,
) -> ToolRegistry:
    """注册全部内置工具。

    有状态的三个工具（todo / read_docs / remember）在这里统一注入，
    这样工具本身不读环境变量，测试里也能指到临时目录。
    """
    todo.configure(Path(session_dir) / "data")
    read_docs.configure(docs_dir)
    remember.configure(memory)

    registry = ToolRegistry()
    for module in _MODULES:
        registry.register(
            module.NAME,
            module.DESCRIPTION,
            module.PARAMS,
            getattr(module, module.NAME),
        )
    return registry
