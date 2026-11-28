"""Pluggable brain interface and its event types."""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Union


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolUse:
    name: str
    tool_id: str | None = None


@dataclass(frozen=True)
class TurnDone:
    session_id: str | None
    subtype: str = "success"
    interrupted: bool = False
    is_error: bool = False
    error: str | None = None


BrainEvent = Union[TextDelta, ToolUse, TurnDone]  # noqa: UP007 (py3.10 runtime alias)


@dataclass
class BrainOptions:
    cwd: str | None = None
    permission_mode: str = "plan"
    model: str | None = None
    allowed_tools: list[str] = field(default_factory=list)
    disallowed_tools: list[str] = field(default_factory=list)
    resume: str | None = None
    continue_conversation: bool = False
    system_prompt_append: str = ""
    claude_cli: str = "claude"
    max_turns: int | None = None


class Brain(abc.ABC):
    """One persistent Claude Code conversation.

    ``send`` returns an async iterator of events; the final event is always a
    :class:`TurnDone`. After :meth:`interrupt`, callers keep iterating until the
    ``TurnDone`` (with ``interrupted=True``) arrives: that is the drain.
    """

    session_id: str | None = None

    @abc.abstractmethod
    async def connect(self) -> None: ...

    @abc.abstractmethod
    def send(self, text: str) -> AsyncIterator[BrainEvent]: ...

    @abc.abstractmethod
    async def interrupt(self) -> None: ...

    @abc.abstractmethod
    async def close(self) -> None: ...

    async def reset(self) -> None:
        """Recover from a turn that did not drain after an interrupt: reconnect to the same session."""
        try:
            await self.close()
        except Exception:
            pass
        await self.connect()
