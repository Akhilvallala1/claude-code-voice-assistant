"""Live tests against the real Claude Code (opt in with --run-live). They use your subscription."""

from __future__ import annotations

import asyncio
import re
import time

import pytest

from claude_code_voice_assistant.brain import BrainOptions, TextDelta, ToolUse, TurnDone
from claude_code_voice_assistant.prompts import spoken_system_prompt

pytestmark = pytest.mark.live
SPOKEN = re.compile(r"<spoken>(.+?)</spoken>", re.S | re.I)


def _opts(tmp_path, **kw) -> BrainOptions:
    return BrainOptions(cwd=str(tmp_path), permission_mode="plan", system_prompt_append=spoken_system_prompt("end"),
                        **kw)


async def _collect(brain, text):
    evs = []
    async for e in brain.send(text):
        evs.append(e)
    return evs


def _text(evs):
    return "".join(e.text for e in evs if isinstance(e, TextDelta))


async def test_live_sdk_spoken_tag_and_tools(tmp_path):
    from claude_code_voice_assistant.brain import SdkBrain

    (tmp_path / "notes.txt").write_text("buy milk\n")
    (tmp_path / "hello.py").write_text("print('hi')\n")
    b = SdkBrain(_opts(tmp_path))
    await b.connect()
    try:
        evs = await _collect(b, "What is two plus two?")
        assert isinstance(evs[-1], TurnDone) and not evs[-1].is_error, evs[-1]
        m = SPOKEN.search(_text(evs))
        assert m and ("four" in m.group(1).lower() or "4" in m.group(1))
        assert _text(evs).rstrip().lower().endswith("</spoken>")
        evs = await _collect(b, "List the files in this folder and tell me what's here.")
        assert isinstance(evs[-1], TurnDone) and not evs[-1].is_error, evs[-1]
        assert any(isinstance(e, ToolUse) for e in evs), "expected a tool call"
        assert SPOKEN.search(_text(evs))
    finally:
        await b.close()
    assert b.session_id


async def test_live_sdk_barge_in_interrupt_then_new_question(tmp_path):
    from claude_code_voice_assistant.brain import SdkBrain

    b = SdkBrain(_opts(tmp_path))
    await b.connect()
    try:
        got_text = asyncio.Event()
        evs: list = []

        async def consume():
            async for e in b.send("Count slowly from one to two hundred, one number per line, then add a spoken tag."):
                evs.append(e)
                if isinstance(e, TextDelta) and len(_text(evs)) > 20:
                    got_text.set()

        task = asyncio.ensure_future(consume())
        await asyncio.wait_for(got_text.wait(), 60)
        t0 = time.monotonic()
        await b.interrupt()
        await asyncio.wait_for(task, 30)
        drain = time.monotonic() - t0
        assert isinstance(evs[-1], TurnDone) and evs[-1].interrupted, evs[-1]
        assert drain < 10
        evs2 = await _collect(b, "Never mind. What is the capital of France?")
        assert isinstance(evs2[-1], TurnDone) and not evs2[-1].is_error, evs2[-1]
        assert "paris" in _text(evs2).lower()
    finally:
        await b.close()


async def test_live_cli_brain_roundtrip(tmp_path):
    import shutil

    if not shutil.which("claude"):
        pytest.skip("claude CLI not on PATH")
    from claude_code_voice_assistant.brain.cli import CliBrain

    b = CliBrain(_opts(tmp_path))
    await b.connect()
    try:
        evs = await _collect(b, "What is two plus two?")
        assert isinstance(evs[-1], TurnDone) and not evs[-1].is_error, evs[-1]
        assert SPOKEN.search(_text(evs))
        evs = await _collect(b, "What number did you just say? Answer with the spoken tag only.")
        assert isinstance(evs[-1], TurnDone) and not evs[-1].is_error, evs[-1]
        t = _text(evs).lower()
        assert "four" in t or "4" in t
    finally:
        await b.close()
