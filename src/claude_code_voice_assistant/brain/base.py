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
    # NF-17: confirm_tools outside plan mode; build_options refuses to run without the hook.
    require_confirm: bool = False
    # R3-02: which tools the hook asks about: "all" (non read-only) or "network" (plan mode: only
    # tools that can send data off the machine). deny_network: refuse those outright (from-talk).
    confirm_scope: str = "all"
    deny_network: bool = False


# R3-02: /talk (from-talk) never lets data leave the machine. MCP tools have no CLI wildcard that
# covers every server, so they are also denied by the PreToolUse hook (deny_network).
FROM_TALK_DISALLOWED_TOOLS: tuple[str, ...] = ("WebFetch", "WebSearch")
NETWORK_TOOLS = frozenset({"WebFetch", "WebSearch"})


def is_network_tool(name: str) -> bool:
    """Tools that can send data off the machine: web access and any MCP tool."""
    return name in NETWORK_TOOLS or name.startswith("mcp__")


# NF-07: every tool is confirmed by voice outside plan mode EXCEPT these read-only ones
READ_ONLY_TOOLS = frozenset({"Read", "Grep", "Glob", "LS", "TodoWrite", "NotebookRead"})  # nothing that leaves the machine


class ConfirmGate:
    """The PreToolUse confirmation callable, created BEFORE the brain (NF-17) and bound to the
    session later. Unbound, it denies (fail closed)."""

    def __init__(self) -> None:
        self.target: Callable[[str, dict[str, Any]], Awaitable[bool]] | None = None

    def bind(self, target: Callable[[str, dict[str, Any]], Awaitable[bool]]) -> None:
        self.target = target

    async def __call__(self, name: str, tool_input: dict[str, Any]) -> bool:
        if self.target is None:
            return False
        return bool(await self.target(name, tool_input))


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


def project_command_names(cwd: str | os.PathLike[str] | None) -> frozenset[str]:
    """Names of the project's own slash commands (.claude/commands/**/*.md). With
    --project-settings these can shadow built-ins such as /review (NF-06)."""
    base = os.path.join(os.fspath(cwd) if cwd else os.getcwd(), ".claude", "commands")
    names: set[str] = set()
    for _root, _dirs, files in os.walk(base):
        for f in files:
            if f.endswith(".md"):
                names.add(f[:-3].lower())
    return frozenset(names)


def user_command_dir() -> str:
    """~/.claude/commands (HOME-relative, so tests can redirect HOME)."""
    return os.path.join(os.path.expanduser("~"), ".claude", "commands")


def custom_command_names(cwd: str | os.PathLike[str] | None) -> frozenset[str]:
    """R3-10: every custom slash command that could shadow a built-in such as /review: the user's
    ~/.claude/commands and the project's .claude/commands (cwd and the process cwd)."""
    names: set[str] = set()
    for base in {user_command_dir(), os.path.join(os.getcwd(), ".claude", "commands")}:
        for _root, _dirs, files in os.walk(base):
            names.update(f[:-3].lower() for f in files if f.endswith(".md"))
    return frozenset(names | project_command_names(cwd))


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
