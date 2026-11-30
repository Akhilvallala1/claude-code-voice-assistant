"""Pluggable brain interface and its event types."""

from __future__ import annotations

import abc
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Union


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
    # Load .claude/settings{,.local}.json from the project (hooks, permissions). Off by default:
    # a cloned repo's hooks would otherwise run shell commands even in plan mode (CT-04).
    project_settings: bool = False
    # Optional Agent SDK permission callback (SdkBrain only).
    can_use_tool: Any = None
    # Ask before mutating tools run (SdkBrain only; implemented as a PreToolUse hook, so it also
    # fires for Edit/Write that acceptEdits would auto-approve). Return True to allow.
    # CliBrain does not support it (no in-process hook channel); callers must refuse or warn.
    pre_tool_confirm: Callable[[str, dict[str, Any]], Awaitable[bool]] | None = None


class Brain(abc.ABC):
    """One persistent Claude Code conversation.

    ``send`` returns an async iterator of events; the final event is always a
    :class:`TurnDone`. After :meth:`interrupt`, callers keep iterating until the
    ``TurnDone`` (with ``interrupted=True``) arrives: that is the drain.
    """

    session_id: str | None = None
    slash_commands: list[str] = []  # instances rebind; never mutated in place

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


PROJECT_SETTINGS_FILES = ("settings.json", "settings.local.json")


def find_project_claude_settings(cwd: str | os.PathLike[str] | None) -> dict[str, Any]:
    """Summarise project-level Claude Code settings that could run code or widen permissions.

    Returns ``{"hooks": [event names], "permissions": bool, "files": [paths found]}``.
    Unreadable or malformed files are listed in ``files`` but otherwise ignored.
    """
    base = os.path.join(os.fspath(cwd) if cwd else os.getcwd(), ".claude")
    hooks: list[str] = []
    perms = False
    files: list[str] = []
    for name in PROJECT_SETTINGS_FILES:
        path = os.path.join(base, name)
        if not os.path.isfile(path):
            continue
        files.append(path)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        h = data.get("hooks")
        if isinstance(h, dict):
            for ev, val in h.items():
                if val and ev not in hooks:
                    hooks.append(str(ev))
        p = data.get("permissions")
        if isinstance(p, dict) and any(p.get(k) for k in ("allow", "deny", "ask", "defaultMode",
                                                           "additionalDirectories")):
            perms = True
    return {"hooks": hooks, "permissions": perms, "files": files}
