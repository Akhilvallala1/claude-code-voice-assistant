"""Per-turn latency instrumentation."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

MARKS = (
    "speech_end",
    "endpoint",
    "stt_done",
    "brain_send",
    "first_delta",
    "first_sentence_ready",
    "tts_first_chunk",
    "first_audio_out",
)


@dataclass
class TurnLatency:
    turn: int
    marks: dict[str, float] = field(default_factory=dict)
    text: str = ""
    info: dict = field(default_factory=dict)  # extra JSONL fields (transcript, reply, spoken)
    finished: bool = False

    def breakdown_ms(self) -> dict[str, float]:
        """Milliseconds of each mark relative to speech_end (or the first mark)."""
        if not self.marks:
            return {}
        t0 = self.marks.get("speech_end", min(self.marks.values()))
        return {k: round((self.marks[k] - t0) * 1000.0, 1) for k in MARKS if k in self.marks}

    def total_ms(self) -> float | None:
        if "speech_end" in self.marks and "first_audio_out" in self.marks:
            return round((self.marks["first_audio_out"] - self.marks["speech_end"]) * 1000.0, 1)
        return None

    def format(self) -> str:
        b = self.breakdown_ms()
        parts = [f"{k}={v:.0f}ms" for k, v in b.items()]
        tot = self.total_ms()
        head = f"[latency] turn {self.turn}: " + (f"end-of-speech -> first audio {tot:.0f} ms | " if tot is not None else "")
        return head + " ".join(parts)


CONTENT_KEYS = frozenset({"transcript", "reply", "spoken"})
MAX_LOG_BYTES = 5 * 1024 * 1024


def append_private(path: Path, line: str, max_bytes: int = MAX_LOG_BYTES) -> None:
    """Append one line to a private (0600) log, rotating to ``<name>.1`` once it exceeds ``max_bytes``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.stat().st_size > max_bytes:
            os.replace(path, path.with_name(path.name + ".1"))
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        if os.name != "nt":
            os.fchmod(fd, 0o600)  # an older 0644 file is tightened too
        os.write(fd, (line + "\n").encode("utf-8"))
    finally:
        os.close(fd)


class DebugLog:
    """``--debug-log``: timing/state events only (no transcripts or replies), JSONL, mode 0600."""

    def __init__(self, path: Path | None, clock: Callable[[], float] = time.monotonic) -> None:
        self.path = path
        self.clock = clock
        self.t0 = clock()

    def __bool__(self) -> bool:
        return self.path is not None

    def __call__(self, event: str, **fields) -> None:
        if self.path is None:
            return
        rec = {"t": round(self.clock() - self.t0, 4), "event": event, **fields}
        try:
            append_private(self.path, json.dumps(rec, default=str))
        except OSError:
            pass


class LatencyTracker:
    def __init__(self, clock: Callable[[], float] = time.monotonic, log_path: Path | None = None,
                 log_content: bool = False) -> None:
        self.clock = clock
        self.log_path = log_path
        self.log_content = log_content
        self.turns: list[TurnLatency] = []
        self.current: TurnLatency | None = None

    def new_turn(self) -> TurnLatency:
        self.current = TurnLatency(turn=len(self.turns) + 1)
        self.turns.append(self.current)
        return self.current

    def mark(self, name: str, t: float | None = None, overwrite: bool = False) -> None:
        if name not in MARKS:
            raise ValueError(f"unknown latency mark {name!r}")
        if self.current is None:
            self.new_turn()
        assert self.current is not None
        if name in self.current.marks and not overwrite:
            return  # first occurrence wins
        self.current.marks[name] = self.clock() if t is None else t

    def note(self, key: str, value) -> None:
        if self.current is not None:
            self.current.info[key] = value

    def finish_turn(self, turn: TurnLatency | None = None) -> TurnLatency | None:
        """Log and close ``turn`` (default: the current turn). Each turn is logged once."""
        cur = turn if turn is not None else self.current
        if cur is None or cur.finished:
            if cur is not None and cur is self.current:
                self.current = None
            return None
        cur.finished = True
        if self.log_path is not None and cur.marks:
            info = {k: v for k, v in cur.info.items() if self.log_content or k not in CONTENT_KEYS}
            rec = {"turn": cur.turn, "wall_time": time.time(), "breakdown_ms": cur.breakdown_ms(),
                   "total_ms": cur.total_ms(), **info}
            append_private(self.log_path, json.dumps(rec))
        if cur is self.current:
            self.current = None
        return cur

    def summary(self) -> dict[str, float]:
        tots = [v for v in (t.total_ms() for t in self.turns) if v is not None]
        if not tots:
            return {}
        s = sorted(tots)
        return {"turns": len(s), "min_ms": s[0], "median_ms": s[len(s) // 2], "max_ms": s[-1]}
