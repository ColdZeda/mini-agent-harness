"""LLM 重试测试：只对 429/5xx/连接类异常重试。"""

from __future__ import annotations

import pytest

from agent_harness.llm import LLMError, client as client_module


class _StatusError(Exception):
    """模拟 openai SDK 的 APIStatusError。"""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class APIConnectionError(Exception):
    """模拟连接类异常：没有 status_code。"""


class TestRetryable:
    @pytest.mark.parametrize("code", [429, 500, 502, 503])
    def test_retryable_status(self, code):
        assert client_module._retryable(_StatusError(code))

    @pytest.mark.parametrize("code", [400, 401, 403, 404])
    def test_non_retryable_status(self, code):
        assert not client_module._retryable(_StatusError(code))

    def test_connection_error_retryable(self):
        """没有 status_code 的连接抖动也必须重试。"""
        assert client_module._retryable(APIConnectionError())

    def test_plain_exception_not_retryable(self):
        assert not client_module._retryable(ValueError("x"))


class TestWithRetry:
    def test_succeeds_after_two_5xx(self, monkeypatch):
        monkeypatch.setattr(client_module, "_SLEEP", lambda _: None)
        calls = {"n": 0}

        def fn():
            calls["n"] += 1
            if calls["n"] <= 2:
                raise _StatusError(503)
            return "ok"

        assert client_module._with_retry(fn) == "ok"
        assert calls["n"] == 3

    def test_401_called_once(self, monkeypatch):
        monkeypatch.setattr(client_module, "_SLEEP", lambda _: None)
        calls = {"n": 0}

        def fn():
            calls["n"] += 1
            raise _StatusError(401)

        with pytest.raises(_StatusError):
            client_module._with_retry(fn)
        assert calls["n"] == 1

    def test_gives_up_after_max_retries(self, monkeypatch):
        monkeypatch.setattr(client_module, "_SLEEP", lambda _: None)
        calls = {"n": 0}

        def fn():
            calls["n"] += 1
            raise _StatusError(500)

        with pytest.raises(_StatusError):
            client_module._with_retry(fn)
        assert calls["n"] == 3

    def test_no_sleep_on_first_success(self, monkeypatch):
        slept = []
        monkeypatch.setattr(client_module, "_SLEEP", lambda s: slept.append(s))
        assert client_module._with_retry(lambda: "ok") == "ok"
        assert slept == []
