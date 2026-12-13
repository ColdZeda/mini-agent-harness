"""跨 session 的长期记忆：召回时机与放置方式。

题目点名要说明这一节，这里是实现。

**召回时机**：一次 run 开始时，用户输入已经写进 session 之后、
拼 context 之前（见 ``runtime._recall_memory``）。
选这个位置的原因：此刻手里有本轮真实意图，召回才准；
再晚就赶不上这一轮的 context 了。

**召回方式**：当前实现是「关键词 + 字符 n-gram」打分，不用向量库。
理由：这个规模的实现里，embedding 的收益抵不过它带来的依赖和不确定性；
关键词召回可解释、可测试，行为完全确定。

**放置位置**：召回结果拼进 system prompt（见 ``context.ContextBuilder.build``），
不作为独立的 user 消息。原因是长期记忆属于「关于用户的既有事实」，
是系统设定的一部分；塞成 user 消息会跟本轮真实输入混在一起，
模型容易把旧事实当成本轮的新要求。

**冲突处理**：本轮 session 里的显式陈述优先于召回结果。
实现上靠 prompt 约定 + 召回内容只标为「既有记忆」而不标为「用户要求」。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _tokens(text: str) -> set[str]:
    """中英文混合的粗粒度切词。"""
    lowered = text.lower()
    words = set(re.findall(r"[a-z0-9_]{2,}", lowered))
    # 中文按 2-gram 切，避免依赖分词库
    cjk = re.findall(r"[\u4e00-\u9fff]", lowered)
    grams = {"".join(cjk[i : i + 2]) for i in range(len(cjk) - 1)}
    return words | grams


_TRAILING = "。.！!？?，,；;、 \t\r\n"


def _normalize(text: str) -> str:
    """归一化后再比较：去掉首尾空白和句末标点。

    ``add`` 判重靠这个函数。同一件事模型两次说出来常常只差一个句号，
    全等比较就会把它当成两条新记忆，于是 system prompt 里出现两行重复。
    只收敛首尾差异，正文一个字不动——否则「广州」和「上海」也会被误并。
    """
    return text.strip().rstrip(_TRAILING)


@dataclass(slots=True)
class MemoryItem:
    """一条记忆。"""

    text: str
    tags: list[str] = field(default_factory=list)
    source_session: str = ""


class MemoryStore:
    """极简长期记忆：JSON 列表 + 关键词打分召回。"""

    def __init__(self, path: str | os.PathLike[str] = ".sessions/memory.json") -> None:
        self.path = Path(path)

    def load(self) -> list[MemoryItem]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        items: list[MemoryItem] = []
        for raw in data if isinstance(data, list) else []:
            if isinstance(raw, dict) and raw.get("text"):
                items.append(
                    MemoryItem(
                        text=str(raw["text"]),
                        tags=list(raw.get("tags", [])),
                        source_session=str(raw.get("source_session", "")),
                    )
                )
        return items

    def save(self, items: list[MemoryItem]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: list[dict[str, Any]] = [
            {"text": item.text, "tags": item.tags, "source_session": item.source_session}
            for item in items
        ]
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, text: str, *, tags: list[str] | None = None, source_session: str = "") -> MemoryItem:
        """写入一条记忆。同一件事只存一条，重复时更新 tags。"""
        items = self.load()
        normalized = _normalize(text)
        for item in items:
            if item.text == normalized:
                item.tags = list(tags or item.tags)
                self.save(items)
                return item
        entry = MemoryItem(text=normalized, tags=list(tags or []), source_session=source_session)
        items.append(entry)
        self.save(items)
        return entry

    def recall(self, *, query: str, top_k: int = 3) -> str:
        """按关键词相关度召回。

        返回拼进 system prompt 的文本；没有命中返回空串。
        召回只做「提供候选」，不替模型决定用不用。
        """
        items = self.load()
        if not items:
            return ""

        query_tokens = _tokens(query)
        if not query_tokens:
            return ""

        scored: list[tuple[int, MemoryItem]] = []
        for item in items:
            item_tokens = _tokens(item.text + " " + " ".join(item.tags))
            score = len(query_tokens & item_tokens)
            if score:
                scored.append((score, item))

        if not scored:
            return ""

        scored.sort(key=lambda pair: -pair[0])
        picked = scored[:top_k]
        lines = [f"- {item.text}" for _, item in picked]
        return "\n".join(lines)
