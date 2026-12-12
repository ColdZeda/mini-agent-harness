"""交互式入口：python -m agent_harness。

支持多 session 切换，用来演示「窗口 1 / 窗口 2 互不影响、可随时接着聊」。
"""

from __future__ import annotations

import sys
from pathlib import Path

from .config import Config, ConfigError
from .context import ContextBuilder
from .llm import LLMError, OpenAICompatibleClient
from .memory import MemoryStore
from .protocol import StopReason
from .runtime import AgentRuntime
from .session import SessionStore, new_session_id
from .tools.builtin import build_default_registry

HELP = """可用命令：
  /new            开一个新窗口（新 session）
  /switch <id>    切换到已有 session（续聊）
  /list           列出所有 session
  /trace          显示上一轮的 trace
  /exit           退出
直接输入文字就是对话。
"""


def build_runtime(config: Config) -> AgentRuntime:
    """组装一个可用的 runtime。"""
    client = OpenAICompatibleClient(
        api_key=config.require_api_key(),
        base_url=config.base_url,
        model=config.model,
        timeout=config.request_timeout,
    )
    store = SessionStore(config.session_dir)
    # 非 session 的数据统一放 data/ 子目录，否则会被 /list 当成 session 列出来
    memory = MemoryStore(Path(config.session_dir) / "data" / "memory.json")
    registry = build_default_registry(
        session_dir=config.session_dir,
        docs_dir=Path("docs"),
        memory=memory,
    )
    return AgentRuntime(
        llm=client,
        registry=registry,
        store=store,
        context=ContextBuilder(config.context),
        memory_provider=memory,
    )


def main(argv: list[str] | None = None) -> int:
    """命令行主循环。``--session <id>`` 指定窗口，方便两个终端各开一个。"""
    import argparse

    parser = argparse.ArgumentParser(prog="agent_harness")
    parser.add_argument("--session", help="使用指定的 session id（续聊）")
    args = parser.parse_args(argv)

    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    try:
        runtime = build_runtime(config)
    except (ConfigError, LLMError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        return 2

    store = runtime.store
    session_id = args.session or new_session_id()
    session = store.load_or_create(session_id)
    last_result = None

    print(f"agent_harness 已启动。当前窗口：{session_id}")
    print(HELP)

    while True:
        try:
            user_input = input(f"[{session_id}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue

        if user_input == "/exit":
            break

        if user_input == "/help":
            print(HELP)
            continue

        if user_input == "/new":
            session_id = new_session_id()
            session = store.load_or_create(session_id)
            print(f"已切换到新窗口：{session_id}")
            continue

        if user_input == "/list":
            ids = store.list_ids()
            if not ids:
                print("还没有保存过 session。")
            else:
                for sid in ids:
                    marker = " <- 当前" if sid == session_id else ""
                    print(f"  {sid}{marker}")
            continue

        if user_input.startswith("/switch"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                print("用法：/switch <session_id>")
                continue
            target = parts[1].strip()
            try:
                # 用 load 不用 load_or_create：id 打错一个字应该报错，
                # 而不是静默开一个空窗口（下次 /list 就多一条垃圾）
                session = store.load(target)
                session_id = target
                print(f"已切换到 {session_id}，历史 {len(session.messages)} 条消息。")
            except Exception as exc:
                print(f"切换失败：{exc}")
            continue

        if user_input == "/trace":
            if last_result is None:
                print("本轮还没有对话。")
            else:
                print(last_result.tracer.to_json())
            continue

        result = runtime.run(session, user_input)
        last_result = result

        if result.compressed:
            print(f"（context 已压缩，丢弃 {result.compressed} 条早期消息）")

        if result.stop_reason is StopReason.ERROR:
            print(f"出错：{result.error}")
        elif result.answer:
            print(result.answer)

        print(f"[{result.tracer.summary()}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
