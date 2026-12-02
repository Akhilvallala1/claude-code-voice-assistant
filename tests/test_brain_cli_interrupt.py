"""CT-06: CliBrain never loses an early interrupt and never orphans ``claude -p``."""

from __future__ import annotations

import asyncio
import os
import sys
import textwrap
import time

import pytest

from claude_code_voice_assistant.brain.base import BrainOptions, TurnDone
from claude_code_voice_assistant.brain.cli import CliBrain

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")

FAKE = textwrap.dedent('''\
    import json, os, signal, sys, time
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # like `trap - INT`: never inherit SIG_IGN (R3-06)
    pidfile = os.environ["FAKE_CLAUDE_PIDFILE"]
    with open(pidfile, "w") as f:
        f.write(str(os.getpid()))
    def out(d):
        sys.stdout.write(json.dumps(d) + "\\n"); sys.stdout.flush()
    def on_int(*_):
        out({"type": "result", "subtype": "error_during_execution", "is_error": True, "session_id": "s1"})
        sys.exit(0)
    if os.environ.get("FAKE_CLAUDE_IGNORE_INT"):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGINT, on_int)
    out({"type": "system", "subtype": "init", "session_id": "s1"})
    for i in range(300):
        out({"type": "stream_event", "session_id": "s1", "event": {"type": "content_block_delta",
             "delta": {"type": "text_delta", "text": "word "}}})
        time.sleep(0.1)
    out({"type": "result", "subtype": "success", "is_error": False, "session_id": "s1"})
''')


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    script = tmp_path / "claude"
    script.write_text(f"#!{sys.executable}\n" + FAKE)
    script.chmod(0o755)
    pidfile = tmp_path / "pid"
    monkeypatch.setenv("FAKE_CLAUDE_PIDFILE", str(pidfile))
    return str(script), pidfile


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still answers kill(0); treat it as dead
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


async def _wait_pid(pidfile, timeout=5.0) -> int:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pidfile.exists() and pidfile.read_text():
            return int(pidfile.read_text())
        await asyncio.sleep(0.02)
    raise AssertionError("fake claude never started")


def test_argv_setting_sources():
    assert "--setting-sources" in CliBrain(BrainOptions()).build_argv("x")
    assert "--setting-sources" not in CliBrain(BrainOptions(project_settings=True)).build_argv("x")


async def test_interrupt_before_spawn_is_not_lost(fake_claude):
    cli, pidfile = fake_claude
    b = CliBrain(BrainOptions(claude_cli=cli))
    events = []

    async def consume():
        async for ev in b.send("hi"):
            events.append(ev)

    task = asyncio.ensure_future(consume())
    await asyncio.sleep(0)  # send() is now awaiting create_subprocess_exec
    t0 = time.monotonic()
    await b.interrupt()
    await asyncio.wait_for(task, 5)
    assert time.monotonic() - t0 < 2.0
    assert isinstance(events[-1], TurnDone) and events[-1].interrupted
    assert b._proc is None
    if pidfile.exists() and pidfile.read_text():  # SIGINT may land before the script even starts
        assert not _alive(int(pidfile.read_text()))


@pytest.mark.parametrize("ignore_int", [False, True])
async def test_task_cancel_and_close_leave_no_process(fake_claude, monkeypatch, ignore_int):
    if ignore_int:
        monkeypatch.setenv("FAKE_CLAUDE_IGNORE_INT", "1")
    cli, pidfile = fake_claude
    b = CliBrain(BrainOptions(claude_cli=cli))

    async def consume():
        async for _ in b.send("hi"):
            pass

    task = asyncio.ensure_future(consume())
    pid = await _wait_pid(pidfile)
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await b.close()
    assert not _alive(pid)


async def test_close_kills_live_turn(fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_IGNORE_INT", "1")
    cli, pidfile = fake_claude
    b = CliBrain(BrainOptions(claude_cli=cli))
    agen = b.send("hi")
    await agen.__anext__()
    pid = await _wait_pid(pidfile)
    await b.close()
    assert not _alive(pid)
    await agen.aclose()
