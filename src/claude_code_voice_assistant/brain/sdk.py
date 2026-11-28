"""Brain backed by the Claude Agent SDK (one persistent ClaudeSDKClient session)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from typing import Any

from .base import Brain, BrainEvent, BrainOptions, TextDelta, ToolUse, TurnDone


class _TurnState:
    def __init__(self) -> None:
        self.saw_delta = False
        self.tool_ids: set[str] = set()
        self.interrupt_requested = False


def map_message(msg: Any, st: _TurnState) -> list[BrainEvent]:
    """Translate one SDK message into brain events (pure; unit-tested with real SDK types)."""
    name = type(msg).__name__
    out: list[BrainEvent] = []
    if name == "StreamEvent":
        if getattr(msg, "parent_tool_use_id", None):
            return out  # sub-agent stream: never spoken
        ev = getattr(msg, "event", None) or {}
        et = ev.get("type")
        if et == "content_block_delta":
            d = ev.get("delta") or {}
            if d.get("type") == "text_delta" and d.get("text"):
                st.saw_delta = True
                out.append(TextDelta(d["text"]))
        elif et == "content_block_start":
            cb = ev.get("content_block") or {}
            if cb.get("type") in ("tool_use", "server_tool_use"):
                tid = cb.get("id")
                if tid is None or tid not in st.tool_ids:
                    if tid:
                        st.tool_ids.add(tid)
                    out.append(ToolUse(cb.get("name", ""), tid))
    elif name == "AssistantMessage":
        if getattr(msg, "parent_tool_use_id", None):
            return out
        for b in getattr(msg, "content", []) or []:
            bn = type(b).__name__
            if bn == "TextBlock" and not st.saw_delta and getattr(b, "text", ""):
                out.append(TextDelta(b.text))  # partial messages disabled / missed: use full text
            elif bn in ("ToolUseBlock", "ServerToolUseBlock"):
                tid = getattr(b, "id", None)
                if tid not in st.tool_ids:
                    if tid:
                        st.tool_ids.add(tid)
                    out.append(ToolUse(getattr(b, "name", ""), tid))
        # a new assistant message (after tool results) may stream again
        st.saw_delta = False
    elif name == "ResultMessage":
        subtype = getattr(msg, "subtype", "success")
        is_error = bool(getattr(msg, "is_error", False))
        interrupted = st.interrupt_requested or subtype == "error_during_execution"
        err = None
        if is_error and not interrupted:
            errs = getattr(msg, "errors", None)
            err = "; ".join(map(str, errs)) if errs else (getattr(msg, "result", None) or subtype)
        out.append(TurnDone(getattr(msg, "session_id", None), subtype, interrupted, is_error, err))
    return out


class SdkBrain(Brain):
    def __init__(self, opts: BrainOptions, client_factory: Callable[[Any], Any] | None = None) -> None:
        self.opts = opts
        self._factory = client_factory
        self._client: Any = None
        self._turn: _TurnState | None = None
        self.session_id = opts.resume

    def build_options(self) -> Any:
        from claude_agent_sdk import ClaudeAgentOptions

        o = self.opts
        kw: dict[str, Any] = dict(
            include_partial_messages=True,
            permission_mode=o.permission_mode,
            system_prompt={"type": "preset", "preset": "claude_code", "append": o.system_prompt_append},
            setting_sources=["user", "project", "local"],
        )
        if o.cwd:
            kw["cwd"] = o.cwd
        if o.model:
            kw["model"] = o.model
        if o.allowed_tools:
            kw["allowed_tools"] = list(o.allowed_tools)
        if o.disallowed_tools:
            kw["disallowed_tools"] = list(o.disallowed_tools)
        if o.resume:
            kw["resume"] = o.resume
        elif o.continue_conversation:
            kw["continue_conversation"] = True
        if o.max_turns:
            kw["max_turns"] = o.max_turns
        return ClaudeAgentOptions(**kw)

    async def connect(self) -> None:
        # Subscription auth: never let a stray API key take precedence.
        os.environ.pop("ANTHROPIC_API_KEY", None)
        if self._factory is not None:
            self._client = self._factory(self.opts)
        else:
            from claude_agent_sdk import ClaudeSDKClient

            self._client = ClaudeSDKClient(options=self.build_options())
        await self._client.connect()

    async def send(self, text: str) -> AsyncIterator[BrainEvent]:  # type: ignore[override]
        if self._client is None:
            await self.connect()
        st = _TurnState()
        self._turn = st
        try:
            await self._client.query(text)
            async for msg in self._client.receive_response():
                for ev in map_message(msg, st):
                    if isinstance(ev, TurnDone):
                        if ev.session_id:
                            self.session_id = ev.session_id
                        yield ev
                        return
                    yield ev
            yield TurnDone(self.session_id, "incomplete", st.interrupt_requested, not st.interrupt_requested,
                           None if st.interrupt_requested else "stream ended without a result")
        except Exception as e:  # surface as a turn error, keep the session alive
            yield TurnDone(self.session_id, "error", st.interrupt_requested, True, f"{type(e).__name__}: {e}")
        finally:
            self._turn = None

    async def interrupt(self) -> None:
        if self._turn is not None:
            self._turn.interrupt_requested = True
        if self._client is not None:
            try:
                await self._client.interrupt()
            except Exception:
                pass

    async def reset(self) -> None:
        if self.session_id:
            self.opts.resume = self.session_id  # reattach to the same conversation
            self.opts.continue_conversation = False
        await self.close()
        await self.connect()

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.disconnect()
            except Exception:
                pass
            self._client = None
