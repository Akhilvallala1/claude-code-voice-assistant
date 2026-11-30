"""Scripted brain for tests and ``--fake`` dry runs."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from .base import Brain, BrainEvent, TextDelta, ToolUse, TurnDone


@dataclass
class FakeReply:
    deltas: list[str]
    tools: list[tuple[int, str]] = field(default_factory=list)  # (before delta index, tool name)


def default_reply(text: str) -> FakeReply:
    body = f"You said: {text}. This is the fake brain."
    return FakeReply(["Here is a ", "detailed on-screen answer.\n\n", "<spo", "ken>", body[:20], body[20:], "</spoken>"])


class FakeBrain(Brain):
    def __init__(self, replies: list[FakeReply] | None = None, delay_s: float = 0.0,
                 session_id: str = "fake-session-0001") -> None:
        self.replies = list(replies or [])
        self.delay_s = delay_s
        self.session_id = session_id
        self.sent: list[str] = []
        self.interrupts = 0
        self.connected = False
        self._interrupt = asyncio.Event()
        self.log: list[str] = []
        # like the SDK PreToolUse hook: awaited before a tool runs; False = denied
        self.pre_tool_confirm = None
        self.denied: list[str] = []

    async def connect(self) -> None:
        self.connected = True
        self.log.append("connect")

    async def send(self, text: str) -> AsyncIterator[BrainEvent]:  # type: ignore[override]
        self.sent.append(text)
        self.log.append(f"send:{text}")
        self._interrupt = asyncio.Event()
        reply = self.replies.pop(0) if self.replies else default_reply(text)
        tools = dict(reply.tools)
        for i, d in enumerate(reply.deltas):
            if self._interrupt.is_set():
                break
            if i in tools:
                yield ToolUse(tools[i], f"tool-{i}")
                if self.pre_tool_confirm is not None and tools[i] in ("Bash", "Write", "Edit", "MultiEdit"):
                    ok = await self.pre_tool_confirm(tools[i], {})
                    self.log.append(f"tool:{tools[i]}:{'allow' if ok else 'deny'}")
                    if not ok:
                        self.denied.append(tools[i])
            if self.delay_s:
                try:
                    await asyncio.wait_for(self._interrupt.wait(), self.delay_s)
                except asyncio.TimeoutError:
                    pass
                if self._interrupt.is_set():
                    break
            else:
                await asyncio.sleep(0)
            yield TextDelta(d)
        if self._interrupt.is_set():
            self.log.append("drained")
            yield TurnDone(self.session_id, "error_during_execution", True, True)
        else:
            self.log.append("done")
            yield TurnDone(self.session_id, "success")

    async def interrupt(self) -> None:
        self.interrupts += 1
        self.log.append("interrupt")
        self._interrupt.set()

    async def close(self) -> None:
        self.connected = False
