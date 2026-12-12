"""配置：全部从环境变量读，代码里不出现任何密钥。

变量名与 ``.env.example`` 一一对应，改这里就要同步改那里。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .context import ContextConfig

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"


class ConfigError(Exception):
    """配置缺失或非法。"""


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} 必须是整数，当前为 {raw!r}") from None


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} 必须是数字，当前为 {raw!r}") from None


@dataclass(slots=True)
class Config:
    """运行时配置。"""

    api_key: str = ""
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    session_dir: Path = field(default_factory=lambda: Path(".sessions"))
    request_timeout: float = 60.0
    context: ContextConfig = field(default_factory=ContextConfig)

    @classmethod
    def from_env(cls) -> Config:
        """从环境变量构造。``.env`` 存在时会被 python-dotenv 加载。"""
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass  # 没装 dotenv 就只用系统环境变量

        try:
            context = ContextConfig(
                max_turns=_int_env("AGENT_MAX_TURNS", 8),
                max_messages=_int_env("AGENT_MAX_HISTORY", 40),
            )
        except ValueError as exc:
            # .env 里把 AGENT_MAX_HISTORY 设得比 keep_recent 还小就是这种情况。
            # 包成 ConfigError，cli 才能打一句人话而不是吐 traceback。
            raise ConfigError(f"context 配置非法：{exc}") from None

        return cls(
            api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            base_url=os.getenv("OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL,
            model=os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_MODEL,
            session_dir=Path(os.getenv("AGENT_SESSION_DIR", ".sessions")),
            request_timeout=_float_env("AGENT_REQUEST_TIMEOUT", 60.0),
            context=context,
        )

    def require_api_key(self) -> str:
        if not self.api_key:
            raise ConfigError("缺少 OPENAI_API_KEY。请复制 .env.example 为 .env 并填入。")
        return self.api_key
