"""Checks for the /talk slash command file (both shipped copies)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "claude_code_voice_assistant" / "data" / "talk.md"
INTEG = ROOT / "integrations" / "claude-code" / "commands" / "talk.md"
GIT_URL = "git+https://github.com/Akhilvallala1/claude-code-voice-assistant"


def _frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    assert lines[0] == "---"
    end = lines.index("---", 1)
    out: dict[str, str] = {}
    for line in lines[1:end]:
        key, sep, value = line.partition(":")
        assert sep, f"bad frontmatter line: {line!r}"
        assert re.fullmatch(r"[a-z-]+", key), key
        out[key] = value.strip()
    return out


def test_copies_identical():
    assert PKG.read_text() == INTEG.read_text()


def test_frontmatter_keys():
    fm = _frontmatter(PKG.read_text())
    assert set(fm) == {"description", "allowed-tools"}  # no argument-hint inviting extra flags
    assert all(fm.values())


def test_allowed_tools_tight():
    tools = _frontmatter(PKG.read_text())["allowed-tools"]
    assert "Bash(claude-talk:*)" not in tools
    assert "python -m" not in tools
    rules = [t.strip() for t in tools.split(",")]
    assert rules == ["Bash(claude-talk from-talk --cwd:*)", "Bash(claude-talk --version)"]
    text = PKG.read_text()
    assert "$ARGUMENTS" not in text
    assert "argument-hint" not in text


def test_install_line_matches_readme():
    readme = (ROOT / "README.md").read_text()
    assert GIT_URL in readme
    text = PKG.read_text()
    assert f"pipx install --python python3.12 {GIT_URL}" in text
    assert "pipx install claude-code-voice-assistant" not in text
    assert "uv tool install claude-code-voice-assistant" not in text


def test_launch_and_background_text():
    text = PKG.read_text()
    assert 'claude-talk from-talk --cwd "$PWD"\n' in text
    assert "run_in_background: true" in text
    assert "foreground" not in text
    assert "--allow-unsafe-mode-from-talk" not in text
    assert "/" + "workspace" not in text
