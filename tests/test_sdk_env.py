"""CT-23 / CT-04 / CT-13: SdkBrain option building has no process-wide side effects."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("claude_agent_sdk")

from claude_code_voice_assistant.brain.base import BrainOptions, find_project_claude_settings  # noqa: E402
from claude_code_voice_assistant.brain.sdk import CONFIRM_TOOLS_MATCHER, SdkBrain  # noqa: E402


class _FakeClient:
    def __init__(self) -> None:
        self.connected = False

    async def connect(self) -> None:
        self.connected = True

    async def disconnect(self) -> None:
        pass


async def test_connect_does_not_mutate_os_environ(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    before = dict(os.environ)
    b = SdkBrain(BrainOptions(), client_factory=lambda o: _FakeClient())
    await b.connect()
    assert dict(os.environ) == before
    await b.close()


def test_build_options_blanks_api_key_for_child_only(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    opts = SdkBrain(BrainOptions()).build_options()
    assert opts.env == {"ANTHROPIC_API_KEY": ""}
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-test-not-real"


def test_setting_sources_default_user_only():
    assert SdkBrain(BrainOptions()).build_options().setting_sources == ["user"]
    o = SdkBrain(BrainOptions(project_settings=True)).build_options()
    assert o.setting_sources == ["user", "project", "local"]


def test_can_use_tool_passed_through():
    async def cb(*a):
        return None

    assert SdkBrain(BrainOptions()).build_options().can_use_tool is None
    assert SdkBrain(BrainOptions(can_use_tool=cb)).build_options().can_use_tool is cb


@pytest.mark.parametrize("answer,decision", [(True, "allow"), (False, "deny"), (RuntimeError("x"), "deny")])
async def test_pre_tool_confirm_hook(answer, decision):
    seen = []

    async def confirm(name, tin):
        seen.append((name, tin))
        if isinstance(answer, Exception):
            raise answer
        return answer

    opts = SdkBrain(BrainOptions(pre_tool_confirm=confirm)).build_options()
    (m,) = opts.hooks["PreToolUse"]
    assert m.matcher == CONFIRM_TOOLS_MATCHER is None  # NF-07: every tool goes through the hook
    out = await m.hooks[0]({"hook_event_name": "PreToolUse", "tool_name": "Write",
                            "tool_input": {"file_path": "a"}}, "t1", None)
    hso = out["hookSpecificOutput"]
    assert hso["hookEventName"] == "PreToolUse" and hso["permissionDecision"] == decision
    assert seen == [("Write", {"file_path": "a"})]
    assert SdkBrain(BrainOptions()).build_options().hooks is None
    assert await m.hooks[0]({"tool_name": "Read", "tool_input": {}}, "t2", None) == {}  # read-only: no opinion


async def test_init_slash_commands_captured():
    from claude_agent_sdk.types import ResultMessage, SystemMessage

    class C(_FakeClient):
        async def query(self, text):
            pass

        async def receive_response(self):
            yield SystemMessage(subtype="init", data={"slash_commands": ["compact", "review"]})
            yield ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                                num_turns=1, session_id="s1")

    b = SdkBrain(BrainOptions(), client_factory=lambda o: C())
    assert b.slash_commands == []
    evs = [e async for e in b.send("hi")]
    assert b.slash_commands == ["compact", "review"] and evs[-1].session_id == "s1"


def test_find_project_claude_settings(tmp_path):
    assert find_project_claude_settings(tmp_path) == {"hooks": [], "permissions": False, "files": []}
    d = tmp_path / ".claude"
    d.mkdir()
    (d / "settings.json").write_text('{"hooks": {"UserPromptSubmit": [{"hooks": []}], "Stop": []},'
                                     ' "permissions": {"allow": ["Bash(*)"]}}')
    (d / "settings.local.json").write_text("{not json")
    r = find_project_claude_settings(tmp_path)
    assert r["hooks"] == ["UserPromptSubmit"] and r["permissions"] is True and len(r["files"]) == 2
    (d / "settings.json").write_text("[1, 2]")
    assert find_project_claude_settings(str(tmp_path))["hooks"] == []


def test_nf17_build_options_fails_closed_without_hook():
    with pytest.raises(RuntimeError):
        SdkBrain(BrainOptions(permission_mode="acceptEdits", require_confirm=True)).build_options()
    assert SdkBrain(BrainOptions(permission_mode="plan", require_confirm=True)).build_options().hooks is None


async def test_nf17_gate_survives_rebuild_and_denies_unbound():
    from claude_code_voice_assistant.brain.base import ConfirmGate

    gate = ConfirmGate()
    b = SdkBrain(BrainOptions(permission_mode="acceptEdits", require_confirm=True, pre_tool_confirm=gate))
    for _ in range(2):  # options rebuilt (reset/reconnect): hook still there
        (m,) = b.build_options().hooks["PreToolUse"]
    out = await m.hooks[0]({"tool_name": "mcp__x__send", "tool_input": {}}, "t", None)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"  # unbound: fail closed

    async def yes(name, tin):
        return True
    gate.bind(yes)
    out = await m.hooks[0]({"tool_name": "WebFetch", "tool_input": {}}, "t", None)
    assert out["hookSpecificOutput"]["permissionDecision"] == "allow"
