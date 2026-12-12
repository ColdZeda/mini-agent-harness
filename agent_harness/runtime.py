"""Agent Runtime 主循环。

整个项目最核心的一个文件。loop 的四步：

1. 接收用户输入
2. 判断是直接回复，还是调用工具
3. 调用工具
4. 根据工具结果判断继续 loop，还是返回给用户

每轮循环的边界条件：

- 模型没要求调工具 -> 直接返回（final_answer）
- 模型要求调工具 -> 执行，把结果回填进 session，再进下一轮
- 达到轮次上限 -> 不再给模型工具，强制它收尾（max_turns）
- LLM 调用失败 / 响应无法解析 -> 记进 trace，返回错误说明（error）

session 是唯一的状态载体：每一轮新增的消息都 append 进去，
所以「记住之前的状态」和「追问」不需要额外机制，重开同一个 session id 即可。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .context import ContextBuilder, render_tool_result
from .llm import LLMClient, LLMError, ParseError, parse_completion
from .protocol import Message, ParsedResponse, StopReason, ToolCall
from .session import Session, SessionStore
from .tools import ToolContext, ToolError, ToolRegistry
from .trace import Tracer, timed


@dataclass(slots=True)
class RunResult:
    """一次 run 的结果。"""

    answer: str
    stop_reason: StopReason
    turns: int
    tracer: Tracer
    compressed: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.stop_reason is not StopReason.ERROR


class AgentRuntime:
    """主循环。

    依赖注入：LLM 客户端、工具注册表、session 存储都是构造时传进来的，
    所以测试可以塞 fake LLM + 临时目录，不需要 monkeypatch 任何东西。
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        registry: ToolRegistry,
        store: SessionStore,
        context: ContextBuilder | None = None,
        memory_provider: Any | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.store = store
        self.context = context or ContextBuilder()
        self.memory_provider = memory_provider

    # ------------------------------------------------------------------
    # 对外入口
    # ------------------------------------------------------------------

    def run(self, session: Session, user_input: str) -> RunResult:
        """处理一次用户输入，直到得到最终答案或触达边界。

        一次 run 结束后 session 已经落盘，调用方可以直接丢弃对象。
        """
        tracer = Tracer()
        session.append(Message.user(user_input))

        # 压缩发生在把历史交给模型之前：先瘦身在算 messages
        compressed = self._maybe_compress(session, tracer)

        memory = self._recall_memory(session, user_input, tracer)

        max_turns = self.context.config.max_turns
        answer = ""
        stop_reason = StopReason.ERROR
        error = ""
        turn = 0

        for turn in range(1, max_turns + 1):
            is_last_turn = turn == max_turns

            try:
                parsed = self._call_llm(session, tracer, memory, turn, allow_tools=not is_last_turn)
            except (LLMError, ParseError) as exc:
                error = str(exc)
                tracer.record_step(turn, "final", f"LLM 失败：{error}")
                break

            # 无论是否继续，这一轮的 assistant 消息都要进 session，
            # 否则下一轮的 tool 结果就没有对应的 tool_call
            session.append(
                Message.assistant(
                    parsed.text,
                    tool_calls=parsed.tool_calls,
                    reasoning=parsed.reasoning,
                )
            )

            if not parsed.wants_tools:
                answer = parsed.text or "（模型没有给出有效回复，可以让我重试）"
                if parsed.raw_finish_reason == "length":
                    answer = "（输出被模型截断）" + answer
                stop_reason = StopReason.FINAL_ANSWER
                tracer.record_step(turn, "final", "模型给出最终答案")
                break

            # 最后一轮不给工具，所以走到这里说明还有轮次可用
            self._execute_tools(session, parsed, tracer, turn)

        else:
            # 循环正常跑完（没有被 break），说明每一轮都在调工具
            stop_reason = StopReason.MAX_TURNS
            tracer.record_step(turn, "final", f"达到轮次上限 {max_turns}，已强制收尾")

        # 兜底：只在"跑满轮次、且一条答案都没拿到"时补这句。
        # not answer 是防御——万一将来 MAX_TURNS 分支已经产生了答案，
        # 不要用"任务可能没完成"把它覆盖掉。
        if stop_reason is StopReason.MAX_TURNS and not answer:
            answer = (
                f"已达到最大轮次上限（{max_turns}），任务可能没有完成。"
                "已保留当前进度，可以让我继续。"
            )

        self._persist(session, tracer)
        return RunResult(
            answer=answer,
            stop_reason=stop_reason,
            turns=turn,
            tracer=tracer,
            compressed=compressed,
            error=error,
        )

    # ------------------------------------------------------------------
    # 内部步骤
    # ------------------------------------------------------------------

    def _call_llm(
        self,
        session: Session,
        tracer: Tracer,
        memory: str,
        turn: int,
        *,
        allow_tools: bool,
    ) -> ParsedResponse:
        """发一轮请求并解析。"""
        messages = self.context.build(session.messages, memory=memory)
        tools = self.registry.to_wire() if allow_tools else []

        with timed() as clock:
            raw = self.llm.complete(messages, tools)

        parsed = parse_completion(raw)

        detail = (
            f"模型要求调用 {len(parsed.tool_calls)} 个工具："
            + ", ".join(c.name for c in parsed.tool_calls)
            if parsed.wants_tools
            else "模型直接回复"
        )
        if parsed.reasoning:
            detail += f"｜思考：{parsed.reasoning[:60]}"
        tracer.record_step(turn, "llm", detail, clock.elapsed_ms)
        return parsed

    def _execute_tools(
        self,
        session: Session,
        parsed: ParsedResponse,
        tracer: Tracer,
        turn: int,
    ) -> None:
        """执行这一轮的全部工具调用，结果回填进 session。

        工具报错不中断 run：把错误文本作为 tool 消息回给模型，
        让它自己决定是改参数重试还是放弃。
        """
        for call in parsed.tool_calls:
            ctx = ToolContext(session_id=session.id, tracer=tracer)
            # 错误信息已经在 _run_one_tool 里记进 trace，这里只要结果和成败
            result, ok = self._run_one_tool(call, ctx, tracer)

            session.append(
                Message.tool(
                    tool_call_id=call.id,
                    name=call.name,
                    content=render_tool_result(call.name, result, ok=ok),
                )
            )

            tracer.record_step(
                turn,
                "tool",
                f"{call.name} -> {'ok' if ok else 'error'}",
            )

    def _run_one_tool(
        self,
        call: ToolCall,
        ctx: ToolContext,
        tracer: Tracer,
    ) -> tuple[str, bool]:
        """执行单个工具调用，返回（结果文本, 是否成功）。"""
        # 参数 JSON 本身就坏了：直接告诉模型，不去碰工具
        if call.has_parse_error:
            detail = call.arguments["_parse_error"]
            message = f"参数不是合法 JSON：{detail}。请重新输出合法 JSON 对象。"
            tracer.record_tool(call.id, call.name, call.arguments, message, ok=False, error=detail)
            return message, False

        with timed() as clock:
            try:
                result = self.registry.dispatch(call.name, call.arguments, ctx)
                ok, error = True, ""
            except ToolError as exc:
                result, ok, error = str(exc), False, str(exc)
            except Exception as exc:  # 工具里的意外异常也不能打断 loop
                result = f"{type(exc).__name__}: {exc}"
                ok, error = False, result

        tracer.record_tool(
            call.id,
            call.name,
            call.arguments,
            result,
            ok=ok,
            elapsed_ms=clock.elapsed_ms,
            error=error,
        )
        return result, ok

    def _maybe_compress(self, session: Session, tracer: Tracer) -> int:
        """需要时压缩 session 历史，返回丢弃条数。"""
        if not self.context.needs_compress(session.messages):
            return 0

        before = len(session.messages)
        new_messages, dropped = self.context.compress(session.messages)
        if dropped <= 0:
            return 0

        session.messages = new_messages
        session.updated_at = time.time()
        tracer.record_step(0, "llm", f"context 压缩：{before} -> {len(new_messages)} 条（丢弃 {dropped}）")
        return dropped

    def _recall_memory(self, session: Session, user_input: str, tracer: Tracer) -> str:
        """跨 session 的长期记忆召回。

        时机：本轮用户输入已经进 session、但还没拼 context 之前。
        这样召回用的是「本轮真实意图」，而不是上一轮的残留。
        """
        if self.memory_provider is None:
            return ""
        try:
            # 记忆是「关于用户的」，不按 session 过滤，所以不传 session_id
            return self.memory_provider.recall(query=user_input) or ""
        except Exception as exc:  # 不中断主流程，但必须留痕：
            # 有了 remember 之后，召回坏掉等于「写了永远召不回」，静默吞掉会没人知道
            tracer.record_step(0, "llm", f"记忆召回失败：{exc}")
            return ""

    def _persist(self, session: Session, tracer: Tracer) -> None:
        """把 session 和本轮 trace 一起落盘。"""
        session.meta["last_trace"] = tracer.to_dict()
        self.store.save(session)
