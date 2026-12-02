"""Fallback brain: the ``claude`` CLI in print mode with stream-json output.

Each turn runs::

    claude -p --output-format stream-json --include-partial-messages --verbose \
        [--resume <session_id>] [--continue] --permission-mode <mode> \
        [--setting-sources user] \
        --append-system-prompt <rules> [--model M] [--allowedTools ...] [--disallowedTools ...] <prompt>

and parses one JSON object per line. Interrupt = SIGINT the process group, then
drain its stdout until EOF; the turn ends as interrupted. An interrupt that lands
before the process is spawned is remembered by a per-turn token and delivered
right after spawn. A turn that ends any other way (task cancelled, generator
closed, ``close()``) never leaves ``claude -p`` running: SIGINT, 2 s grace, kill.

``BrainOptions.pre_tool_confirm`` is not supported here (SDK brain only).
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections.abc import AsyncIterator

from .base import Brain, BrainEvent, BrainOptions, TextDelta, ToolUse, TurnDone


class StreamJsonParser:
    """Stateful parser for ``claude -p --output-format stream-json`` lines."""

    def __init__(self) -> None:
        self.session_id: str | None = None
        self.saw_delta = False
        self.tool_ids: set[str] = set()
        self.done: TurnDone | None = None

    def feed_line(self, line: str, interrupted: bool = False) -> list[BrainEvent]:
        line = line.strip()
        if not line:
            return []
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            return []
        if not isinstance(d, dict):
            return []
        if d.get("session_id"):
            self.session_id = d["session_id"]
        t = d.get("type")
        out: list[BrainEvent] = []
        if t == "stream_event":
            if d.get("parent_tool_use_id"):
                return out
            ev = d.get("event") or {}
            et = ev.get("type")
            if et == "content_block_delta":
                delta = ev.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    self.saw_delta = True
                    out.append(TextDelta(delta["text"]))
            elif et == "content_block_start":
                cb = ev.get("content_block") or {}
                if cb.get("type") in ("tool_use", "server_tool_use"):
                    tid = cb.get("id")
                    if tid not in self.tool_ids:
                        if tid:
                            self.tool_ids.add(tid)
                        out.append(ToolUse(cb.get("name", ""), tid))
        elif t == "assistant":
            if d.get("parent_tool_use_id"):
                return out
            for b in (d.get("message") or {}).get("content") or []:
                bt = b.get("type")
                if bt == "text" and not self.saw_delta and b.get("text"):
                    out.append(TextDelta(b["text"]))
                elif bt in ("tool_use", "server_tool_use"):
                    tid = b.get("id")
                    if tid not in self.tool_ids:
                        if tid:
                            self.tool_ids.add(tid)
                        out.append(ToolUse(b.get("name", ""), tid))
            self.saw_delta = False
        elif t == "result":
            subtype = d.get("subtype", "success")
            is_error = bool(d.get("is_error", False))
            intr = interrupted or subtype == "error_during_execution"
            err = None
            if is_error and not intr:
                err = str(d.get("result") or d.get("errors") or subtype)
            self.done = TurnDone(self.session_id, subtype, intr, is_error, err)
            out.append(self.done)
        return out


class _Turn:
    """Per-turn cancel token; lives from the start of ``send()`` until the turn ends."""

    __slots__ = ("cancelled", "proc")

    def __init__(self) -> None:
        self.cancelled = False
        self.proc: asyncio.subprocess.Process | None = None


_POSIX = sys.platform != "win32"


def _reset_sigint() -> None:
    """Child-side: a background parent (nohup ... &) hands down SIGINT=SIG_IGN; restore it (R3-06)."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _signal_proc(p: asyncio.subprocess.Process, sig: int) -> None:
    """Send ``sig`` to the process group (POSIX) or the process (Windows)."""
    if p.returncode is not None:
        return
    try:
        if _POSIX:
            os.killpg(p.pid, sig)  # start_new_session=True: pgid == pid
        elif sig == signal.SIGINT:
            p.terminate()
        else:
            p.kill()
    except (ProcessLookupError, PermissionError):
        pass


async def _stop_proc(p: asyncio.subprocess.Process, grace: float) -> None:
    """SIGINT the group, wait ``grace`` seconds, then SIGKILL the group."""
    if p.returncode is None:
        _signal_proc(p, signal.SIGINT)
        try:
            await asyncio.wait_for(asyncio.shield(p.wait()), grace)
        except asyncio.TimeoutError:
            pass
    # Kill the group even if the leader exited: tool grandchildren may linger.
    if _POSIX:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    elif p.returncode is None:
        try:
            p.kill()
        except ProcessLookupError:
            pass
    if p.returncode is None:
        try:
            await asyncio.wait_for(asyncio.shield(p.wait()), 2.0)
        except asyncio.TimeoutError:
            pass


class CliBrain(Brain):
    def __init__(self, opts: BrainOptions) -> None:
        self.opts = opts
        self.session_id = opts.resume
        self._turn: _Turn | None = None
        self._first = True

    @property
    def _proc(self) -> asyncio.subprocess.Process | None:
        t = self._turn
        return t.proc if t is not None else None

    def build_argv(self, prompt: str) -> list[str]:
        o = self.opts
        argv = [o.claude_cli, "-p", "--output-format", "stream-json", "--include-partial-messages", "--verbose",
                "--permission-mode", o.permission_mode]
        if not o.project_settings:
            argv += ["--setting-sources", "user"]  # no repo-controlled hooks/permissions (CT-04)
        if self.session_id:
            argv += ["--resume", self.session_id]
        elif o.continue_conversation and self._first:
            argv += ["--continue"]
        if o.system_prompt_append:
            argv += ["--append-system-prompt", o.system_prompt_append]
        if o.model:
            argv += ["--model", o.model]
        if o.allowed_tools:
            argv += ["--allowedTools", ",".join(o.allowed_tools)]
        if o.disallowed_tools:
            argv += ["--disallowedTools", ",".join(o.disallowed_tools)]
        if o.max_turns:
            argv += ["--max-turns", str(o.max_turns)]
        argv += ["--", prompt]
        return argv

    async def connect(self) -> None:
        return None  # one process per turn; nothing to warm up

    async def send(self, text: str) -> AsyncIterator[BrainEvent]:  # type: ignore[override]
        env = dict(os.environ)
        env.pop("ANTHROPIC_API_KEY", None)
        argv = self.build_argv(text)
        turn = _Turn()
        self._turn = turn
        parser = StreamJsonParser()
        err_task: asyncio.Future[None] | None = None
        try:
            try:
                turn.proc = await asyncio.create_subprocess_exec(
                    *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    stdin=asyncio.subprocess.DEVNULL, cwd=self.opts.cwd or None, env=env,
                    limit=16 * 1024 * 1024, start_new_session=_POSIX,
                    preexec_fn=_reset_sigint if _POSIX else None,
                )
            except FileNotFoundError:
                yield TurnDone(self.session_id, "error", False, True, f"claude CLI not found: {self.opts.claude_cli}")
                return
            self._first = False
            proc = turn.proc
            if turn.cancelled:  # interrupt arrived while spawning: deliver it now
                _signal_proc(proc, signal.SIGINT)
            assert proc.stdout is not None
            err_chunks: list[bytes] = []

            async def _read_stderr() -> None:
                if proc.stderr is not None:
                    while True:
                        b = await proc.stderr.read(65536)
                        if not b:
                            break
                        err_chunks.append(b)
                        del err_chunks[:-8]

            err_task = asyncio.ensure_future(_read_stderr())
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                for ev in parser.feed_line(raw.decode("utf-8", "replace"), turn.cancelled):
                    if isinstance(ev, TurnDone) and ev.session_id:
                        self.session_id = ev.session_id
                    if turn.cancelled and isinstance(ev, (TextDelta, ToolUse)):
                        continue  # draining
                    yield ev
            rc = await proc.wait()
            if parser.session_id:
                self.session_id = parser.session_id
            if parser.done is None:
                try:
                    await asyncio.wait_for(err_task, 1.0)
                except asyncio.TimeoutError:
                    pass
                stderr = b"".join(err_chunks)
                if turn.cancelled:
                    yield TurnDone(self.session_id, "error_during_execution", True, True, None)
                else:
                    msg = stderr.decode("utf-8", "replace").strip()[-500:] or f"claude exited with code {rc}"
                    yield TurnDone(self.session_id, "error", False, True, msg)
        finally:
            if err_task is not None and not err_task.done():
                err_task.cancel()
            if turn.proc is not None and turn.proc.returncode is None:
                await _stop_proc(turn.proc, 2.0)
            elif turn.proc is not None and _POSIX:
                await _stop_proc(turn.proc, 0.0)  # leader gone: reap any group stragglers
            if self._turn is turn:
                self._turn = None

    async def interrupt(self) -> None:
        t = self._turn
        if t is None:
            return
        t.cancelled = True
        p = t.proc
        if p is not None and p.returncode is None:
            _signal_proc(p, signal.SIGINT)
            try:
                await asyncio.wait_for(asyncio.shield(p.wait()), 3.0)
            except asyncio.TimeoutError:
                _signal_proc(p, signal.SIGKILL if _POSIX else signal.SIGTERM)

    async def close(self) -> None:
        t = self._turn
        if t is not None:
            t.cancelled = True
            if t.proc is not None:
                await _stop_proc(t.proc, 2.0)
