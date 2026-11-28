from __future__ import annotations

import pytest

from claude_code_voice_assistant.text.tool_status import DEFAULT_STATUS, ToolStatusAnnouncer, status_for_tool


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


@pytest.mark.parametrize(
    "name,expected",
    [("Read", "Reading files."), ("Bash", "Running a command."), ("WebSearch", "Searching the web."),
     ("Edit", "Editing a file."), ("MultiEdit", "Editing a file."), ("Grep", "Searching the code."),
     ("mcp__github__search", "Using an external tool."), ("SomethingNew", DEFAULT_STATUS)],
)
def test_mapping(name, expected):
    assert status_for_tool(name) == expected


def test_no_paths_or_names_in_status():
    for name in ("Read", "Bash", "Write", "mcp__x__y"):
        s = status_for_tool(name)
        assert "/" not in s and "\\" not in s and "mcp" not in s


def test_rate_limit_and_no_repeat():
    c = Clock()
    a = ToolStatusAnnouncer(min_interval_s=4.0, clock=c)
    assert a.on_tool_use("Read", audio_busy=False) == "Reading files."
    c.t = 1.0
    assert a.on_tool_use("Bash", audio_busy=False) is None  # rate limited
    c.t = 5.0
    assert a.on_tool_use("Read", audio_busy=False) is None  # same as last: never back-to-back
    assert a.on_tool_use("Bash", audio_busy=False) == "Running a command."
    c.t = 20.0
    assert a.on_tool_use("Glob", audio_busy=False) == "Looking for files."


def test_skipped_when_audio_busy():
    c = Clock()
    a = ToolStatusAnnouncer(clock=c)
    assert a.on_tool_use("Read", audio_busy=True) is None
    assert a.on_tool_use("Read", audio_busy=False) == "Reading files."


def test_disabled():
    assert ToolStatusAnnouncer(enabled=False).on_tool_use("Read", False) is None


def test_reset_turn_allows_same_status_next_turn():
    c = Clock()
    a = ToolStatusAnnouncer(min_interval_s=1.0, clock=c)
    a.on_tool_use("Read", False)
    a.reset_turn()
    c.t = 2.0
    assert a.on_tool_use("Read", False) == "Reading files."
