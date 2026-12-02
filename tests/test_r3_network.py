"""R3-02: network tools (WebFetch, WebSearch, mcp__*) are never run unconfirmed."""

from __future__ import annotations

import asyncio

import pytest

from claude_code_voice_assistant.brain.base import FROM_TALK_DISALLOWED_TOOLS, READ_ONLY_TOOLS, BrainOptions
from claude_code_voice_assistant.brain.sdk import SdkBrain


def test_websearch_not_read_only():
    assert not {"WebSearch", "WebFetch"} & READ_ONLY_TOOLS


async def _decide(opts, name):
    (m,) = SdkBrain(opts).build_options().hooks["PreToolUse"]
    return await m.hooks[0]({"tool_name": name, "tool_input": {}}, "t", None)


@pytest.mark.parametrize("tool", ["WebFetch", "WebSearch", "mcp__x__send"])
async def test_plan_mode_asks_before_network_tools(tool):
    asked = []

    async def confirm(name, tin):
        asked.append(name)
        return False

    o = BrainOptions(permission_mode="plan", pre_tool_confirm=confirm, confirm_scope="network")
    out = await _decide(o, tool)
    assert asked == [tool] and out["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert await _decide(o, "Bash") == {}  # plan mode itself handles local tools


@pytest.mark.parametrize("tool", ["WebFetch", "WebSearch", "mcp__x__send"])
async def test_from_talk_denies_network_without_asking(tool):
    async def confirm(name, tin):
        raise AssertionError("must not ask")

    o = BrainOptions(permission_mode="plan", pre_tool_confirm=confirm, confirm_scope="network", deny_network=True)
    assert (await _decide(o, tool))["hookSpecificOutput"]["permissionDecision"] == "deny"
    o2 = BrainOptions(permission_mode="plan", deny_network=True)
    assert (await _decide(o2, tool))["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_from_talk_config_disallows_network(tmp_path):
    from claude_code_voice_assistant.cli import check_mode_safety, from_talk_config

    cfg = from_talk_config(str(tmp_path), env={"CCVA_ALLOW_NETWORK_TOOLS": "1"})
    assert {"WebFetch", "WebSearch"} <= set(cfg.disallowed_tools) == set(FROM_TALK_DISALLOWED_TOOLS)
    assert cfg.deny_network_tools and not cfg.allow_network_tools
    assert check_mode_safety(cfg, env={"CLAUDECODE": "1"}) is None


def test_allow_network_tools_refused_under_claudecode():
    from claude_code_voice_assistant.cli import check_mode_safety
    from claude_code_voice_assistant.config import Config

    assert "--allow-network-tools" in check_mode_safety(Config(allow_network_tools=True), env={"CLAUDECODE": "1"})
    assert check_mode_safety(Config(allow_network_tools=True), env={}) is None


@pytest.mark.parametrize("tool", ["WebFetch", "WebSearch", "mcp__x__send"])
async def test_session_confirm_tool_asks_for_network(tool):
    from claude_code_voice_assistant.brain.fake import FakeBrain
    from test_qa_regressions import text_session

    s, _ = text_session(FakeBrain([]), confirm_tools=True, confirm_timeout_s=0.3)
    s._loop = asyncio.get_running_loop()
    s._tts_q = asyncio.Queue()
    assert await s.confirm_tool(tool, {}) is False  # asked, unanswered -> denied
    assert any("wants to" in x for x in s.result.spoken)
