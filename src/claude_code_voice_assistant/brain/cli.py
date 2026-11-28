"""Fallback brain: the ``claude`` CLI in print mode with stream-json output.

Each turn runs::

    claude -p --output-format stream-json --include-partial-messages --verbose \
        [--resume <session_id>] [--continue] --permission-mode <mode> \
        --append-system-prompt <rules> [--model M] [--allowedTools ...] [--disallowedTools ...] <prompt>

and parses one JSON object per line. Interrupt = terminate the process, then
drain its stdout until EOF; the turn ends as interrupted.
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


class CliBrain(Brain):
    def __init__(self, opts: BrainOptions) -> None:
        self.opts = opts
        self.session_id = opts.resume
        self._proc: asyncio.subprocess.Process | None = None
        self._interrupted = False
        self._first = True

    def build_argv(self, prompt: str) -> list[str]:
        o = self.opts
        argv = [o.claude_cli, "-p", "--output-format", "stream-json", "--include-partial-messages", "--verbose",
                "--permission-mode", o.permission_mode]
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
        self._interrupted = False
        parser = StreamJsonParser()
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, stdin=asyncio.subprocess.DEVNULL,
                cwd=self.opts.cwd or None, env=env, limit=16 * 1024 * 1024,
            )
        except FileNotFoundError:
            yield TurnDone(self.session_id, "error", False, True, f"claude CLI not found: {self.opts.claude_cli}")
            return
        self._first = False
        proc = self._proc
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
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                for ev in parser.feed_line(raw.decode("utf-8", "replace"), self._interrupted):
                    if isinstance(ev, TurnDone) and ev.session_id:
                        self.session_id = ev.session_id
                    if self._interrupted and isinstance(ev, (TextDelta, ToolUse)):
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
                if self._interrupted:
                    yield TurnDone(self.session_id, "error_during_execution", True, True, None)
                else:
                    msg = stderr.decode("utf-8", "replace").strip()[-500:] or f"claude exited with code {rc}"
                    yield TurnDone(self.session_id, "error", False, True, msg)
        finally:
            if not err_task.done():
                err_task.cancel()
            self._proc = None

    async def interrupt(self) -> None:
        self._interrupted = True
        p = self._proc
        if p is not None and p.returncode is None:
            try:
                if sys.platform != "win32":
                    p.send_signal(signal.SIGINT)
                else:
                    p.terminate()
            except ProcessLookupError:
                return
            try:
                await asyncio.wait_for(p.wait(), 3.0)
            except asyncio.TimeoutError:
                p.kill()

    async def close(self) -> None:
        if self._proc is not None:
            await self.interrupt()
