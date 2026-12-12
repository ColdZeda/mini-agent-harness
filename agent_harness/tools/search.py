"""search：mock 检索。

题目允许 mock。这里用一份固定语料 + 关键词打分，行为确定、可测试。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .base import ToolContext

_CORPUS: list[dict[str, str]] = [
    {
        "title": "Agent harness 是什么",
        "body": "Agent harness 是承载 Agent 循环的运行时：负责接收输入、调用模型、执行工具、管理上下文与 session，并把过程记录成 trace。",
        "tags": "agent harness runtime loop",
    },
    {
        "title": "function calling 的工作方式",
        "body": "模型在响应里返回 tool_calls 字段，里面是工具名和 JSON 参数。运行时执行后把结果作为 tool 消息回传，模型据此继续。",
        "tags": "function calling tool_calls tool",
    },
    {
        "title": "context 压缩的常见做法",
        "body": "常见方案有截断、摘要、混合。截断实现最简单且不引入额外模型调用；摘要保留信息更完整但成本高。",
        "tags": "context 压缩 截断 摘要 memory",
    },
    {
        "title": "session 隔离的意义",
        "body": "不同窗口对应不同 session，消息与工具状态按 session 分开存储，用户可以随时回到任一窗口继续对话而互不影响。",
        "tags": "session 隔离 多窗口",
    },
    {
        "title": "天气查询说明",
        "body": "本项目的 weather 工具是 mock 实现，返回固定数据，不联网。",
        "tags": "weather 天气 mock",
    },
]


class SearchParams(BaseModel):
    """search 的参数。"""

    query: str = Field(..., description="检索关键词", min_length=1, max_length=100)
    top_k: int = Field(3, description="返回条数", ge=1, le=5)


def search(query: str, top_k: int, *, ctx: ToolContext) -> str:
    """关键词检索，返回命中条目的标题与正文。"""
    normalized = query.lower().replace("，", " ").replace(",", " ")
    keywords = [k for k in normalized.split() if k]
    if not keywords:
        keywords = [normalized]

    scored: list[tuple[int, dict[str, str]]] = []
    for entry in _CORPUS:
        haystack = " ".join([entry["title"], entry["body"], entry["tags"]]).lower()
        score = sum(1 for kw in keywords if kw in haystack)
        if score:
            scored.append((score, entry))

    if not scored:
        return f"没有找到与「{query}」相关的内容。"

    scored.sort(key=lambda item: -item[0])
    hits = scored[:top_k]

    lines = [f"检索「{query}」命中 {len(hits)} 条："]
    for index, (score, entry) in enumerate(hits, start=1):
        title = entry["title"]
        body = entry["body"]
        lines.append(f"{index}. {title}（相关度 {score}）")
        lines.append(f"   {body}")
    return "\n".join(lines)


NAME = "search"
DESCRIPTION = "检索知识库。查资料、找概念解释时用它。"
PARAMS = SearchParams
