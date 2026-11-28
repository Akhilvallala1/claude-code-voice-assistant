"""Per-turn latency instrumentation."""

from __future__ import annotations

import json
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


class LatencyTracker:
    def __init__(self, clock: Callable[[], float] = time.monotonic, log_path: Path | None = None) -> None:
        self.clock = clock
        self.log_path = log_path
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
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {"turn": cur.turn, "wall_time": time.time(), "breakdown_ms": cur.breakdown_ms(),
                   "total_ms": cur.total_ms(), **cur.info}
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        if cur is self.current:
            self.current = None
        return cur

    def summary(self) -> dict[str, float]:
        tots = [t.total_ms() for t in self.turns if t.total_ms() is not None]
        if not tots:
            return {}
        s = sorted(tots)
        return {"turns": len(s), "min_ms": s[0], "median_ms": s[len(s) // 2], "max_ms": s[-1]}
