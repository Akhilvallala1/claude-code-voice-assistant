"""Spoken status lines for tool use (no paths, rate limited, no back-to-back repeats)."""

from __future__ import annotations

from collections.abc import Callable

TOOL_STATUS: dict[str, str] = {
    "Read": "Reading files.",
    "NotebookRead": "Reading files.",
    "Glob": "Looking for files.",
    "LS": "Looking for files.",
    "Grep": "Searching the code.",
    "Bash": "Running a command.",
    "BashOutput": "Checking a command.",
    "KillShell": "Stopping a command.",
    "Edit": "Editing a file.",
    "MultiEdit": "Editing a file.",
    "Write": "Writing a file.",
    "NotebookEdit": "Editing a notebook.",
    "WebSearch": "Searching the web.",
    "WebFetch": "Fetching a web page.",
    "Task": "Starting a helper agent.",
    "Agent": "Starting a helper agent.",
    "TodoWrite": "Updating the plan.",
    "ExitPlanMode": "Finishing the plan.",
}
DEFAULT_STATUS = "Using a tool."


def status_for_tool(name: str) -> str:
    if name in TOOL_STATUS:
        return TOOL_STATUS[name]
    if name.startswith("mcp__"):
        return "Using an external tool."
    return DEFAULT_STATUS


class ToolStatusAnnouncer:
    """Decides whether a tool-use event should produce a spoken status line."""

    def __init__(self, min_interval_s: float = 4.0, clock: Callable[[], float] | None = None,
                 enabled: bool = True) -> None:
        import time

        self.min_interval_s = min_interval_s
        self.clock = clock or time.monotonic
        self.enabled = enabled
        self._last_text: str | None = None
        self._last_time: float | None = None

    def reset_turn(self) -> None:
        self._last_text = None

    def on_tool_use(self, name: str, audio_busy: bool) -> str | None:
        if not self.enabled:
            return None
        text = status_for_tool(name)
        now = self.clock()
        if audio_busy:
            return None
        if text == self._last_text:
            return None
        if self._last_time is not None and now - self._last_time < self.min_interval_s:
            return None
        self._last_text = text
        self._last_time = now
        return text
