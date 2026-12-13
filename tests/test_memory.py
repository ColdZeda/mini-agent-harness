"""Memory 测试：召回时机与放置方式。"""

from __future__ import annotations

from agent_harness.memory import MemoryStore, _tokens


class TestTokens:
    def test_english_words(self):
        assert "agent" in _tokens("Agent harness")

    def test_chinese_bigram(self):
        tokens = _tokens("天气查询")
        assert "天气" in tokens
        assert "气查" in tokens

    def test_single_char_ignored(self):
        assert _tokens("a") == set()


class TestStore:
    def test_add_and_load(self, tmp_path):
        store = MemoryStore(tmp_path / "m.json")
        store.add("用户喜欢简洁的回答", tags=["偏好"])
        items = store.load()
        assert len(items) == 1
        assert items[0].text == "用户喜欢简洁的回答"
        assert items[0].tags == ["偏好"]

    def test_empty_store(self, tmp_path):
        store = MemoryStore(tmp_path / "m.json")
        assert store.load() == []

    def test_dedup_by_text(self, tmp_path):
        """重复文本不重复存，只更新 tags。"""
        store = MemoryStore(tmp_path / "m.json")
        store.add("同一件事", tags=["a"])
        store.add("同一件事", tags=["b"])
        items = store.load()
        assert len(items) == 1
        assert items[0].tags == ["b"]

    def test_dedup_ignores_trailing_punctuation(self, tmp_path):
        """真机跑出来的：同一件事两次差一个句号，不能存成两条。"""
        store = MemoryStore(tmp_path / "m.json")
        store.add("用户住在广州。")
        store.add("用户住在广州")
        items = store.load()
        assert len(items) == 1
        assert items[0].text == "用户住在广州"

    def test_dedup_ignores_surrounding_space(self, tmp_path):
        store = MemoryStore(tmp_path / "m.json")
        store.add("  用户住在广州  ")
        store.add("用户住在广州。")
        assert len(store.load()) == 1

    def test_different_text_not_merged(self, tmp_path):
        """只收敛首尾差异，正文不同仍然是两条。"""
        store = MemoryStore(tmp_path / "m.json")
        store.add("用户住在广州")
        store.add("用户住在上海")
        assert len(store.load()) == 2

    def test_corrupt_file_returns_empty(self, tmp_path):
        """记忆文件坏了不能炸，返回空即可。"""
        path = tmp_path / "m.json"
        path.write_text("{not json", encoding="utf-8")
        assert MemoryStore(path).load() == []


class TestRecall:
    """召回。"""

    def test_recall_hit(self, tmp_path):
        store = MemoryStore(tmp_path / "m.json")
        store.add("用户在做 Agent harness 笔试题")
        result = store.recall(query="agent harness 怎么写")
        assert "笔试题" in result

    def test_recall_miss_returns_empty(self, tmp_path):
        store = MemoryStore(tmp_path / "m.json")
        store.add("用户喜欢简洁的回答")
        assert store.recall(query="量子引力") == ""

    def test_recall_empty_store(self, tmp_path):
        store = MemoryStore(tmp_path / "m.json")
        assert store.recall(query="任何") == ""

    def test_recall_top_k(self, tmp_path):
        store = MemoryStore(tmp_path / "m.json")
        for i in range(5):
            store.add(f"agent 相关记忆 {i}")
        result = store.recall(query="agent", top_k=2)
        assert result.count("\n") == 1

    def test_recall_ranks_by_overlap(self, tmp_path):
        """命中词多的排前面。"""
        store = MemoryStore(tmp_path / "m.json")
        store.add("agent")
        store.add("agent harness runtime loop")
        result = store.recall(query="agent harness runtime loop", top_k=1)
        assert "runtime" in result

    def test_recall_empty_query(self, tmp_path):
        store = MemoryStore(tmp_path / "m.json")
        store.add("x agent")
        assert store.recall(query="") == ""

    def test_recall_uses_tags(self, tmp_path):
        store = MemoryStore(tmp_path / "m.json")
        store.add("用户住在北京", tags=["location", "城市"])
        result = store.recall(query="location")
        assert "北京" in result
