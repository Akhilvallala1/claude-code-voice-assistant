"""End-to-end smoke/latency run in --wav mode with real VAD, STT, Claude and TTS.

Usage:  python scripts/e2e_wav.py OUT_DIR [--cold N] [--warm] [-- extra claude-talk args]

Test questions are synthesized with the local Piper voice into OUT_DIR (keep it
outside the repo). Each run calls `claude-talk --wav in.wav --out-wav out.wav
--latency-log OUT_DIR/e2e.jsonl` as a subprocess. The wav is fed to the session
in real time (10 ms frames paced by the wall clock), so end-of-speech is the
real time the last voiced frame arrived and the endpoint fires after the
configured endpoint silence.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from claude_code_voice_assistant.audio.wavio import resample, write_wav
from claude_code_voice_assistant.bench import make_tts, pct, synth
from claude_code_voice_assistant.models import ModelManager

QUESTIONS = [
    ("what is two plus two", False),
    ("what is the capital of france", False),
    ("say hello in five words", False),
    ("how many days are in a week", False),
    ("what color is the sky on a clear day", False),
    ("list the files in this folder and tell me what's here", True),
]
SR = 16000


def speech(tts, text: str) -> np.ndarray:
    return resample(synth(tts, text), tts.sample_rate, SR).astype(np.float32)


def z(s: float) -> np.ndarray:
    return np.zeros(int(s * SR), np.float32)


def stage_table(recs: list[dict]) -> str:
    keys = ["endpoint", "stt_done", "brain_send", "first_delta", "first_sentence_ready", "tts_first_chunk",
            "first_audio_out"]
    lines = ["| mark (ms after end of speech) | median | p90 |", "|---|---|---|"]
    for k in keys:
        xs = [r["breakdown_ms"][k] for r in recs if k in r.get("breakdown_ms", {})]
        if xs:
            lines.append(f"| {k} | {statistics.median(xs):.0f} | {pct(xs, 0.9):.0f} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--cold", type=int, default=3, help="cold single-question sessions (one process each)")
    ap.add_argument("--warm", action="store_true", help="also run one warm session with all questions")
    ap.add_argument("--gap", type=float, default=9.0, help="silence between questions in the warm wav")
    ap.add_argument("--timeout", type=float, default=300.0, help="per-run timeout in seconds")
    ap.add_argument("--tag", default="run", help="label stored with each JSONL record")
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[: argv.index("--")] if "--" in argv else argv)
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tts = make_tts(ModelManager(), "piper-lessac-medium", 2)
    cwd = Path(tempfile.mkdtemp(prefix="ccva-e2e-cwd-", dir=out))
    (cwd / "notes.txt").write_text("buy milk\n")
    (cwd / "hello.py").write_text("print('hi')\n")
    log = out / "e2e.jsonl"
    runs = []
    for i, (q, _tool) in enumerate(QUESTIONS[: a.cold] if a.cold <= len(QUESTIONS) else QUESTIONS):
        wav = out / f"q{i}.wav"
        write_wav(wav, np.concatenate([z(0.5), speech(tts, q), z(4.0)]), SR)
        runs.append(("cold", [q], wav))
    if a.warm:
        parts = [z(0.5)]
        for q, _ in QUESTIONS:
            parts += [speech(tts, q), z(a.gap)]
        wav = out / "warm.wav"
        write_wav(wav, np.concatenate(parts), SR)
        runs.append(("warm", [q for q, _ in QUESTIONS], wav))
    for kind, _qs, wav in runs:
        part = out / f"{wav.stem}.part.jsonl"
        part.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "claude_code_voice_assistant", "--wav", str(wav), "--out-wav",
               str(out / f"{wav.stem}.reply.wav"), "--latency-log", str(part), "--cwd", str(cwd), *extra]
        t0 = time.monotonic()
        logf = out / f"{wav.stem}.{a.tag}.log"
        with logf.open("w", encoding="utf-8") as lf:
            try:
                p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, timeout=a.timeout)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        wall = time.monotonic() - t0
        recs = [json.loads(x) for x in part.read_text().splitlines()] if part.exists() else []
        with log.open("a", encoding="utf-8") as f:
            for r in recs:
                r.update(tag=a.tag, kind=kind, wav=wav.name, args=extra)
                f.write(json.dumps(r) + "\n")
        print(f"[{kind}] {wav.name}: exit {rc}, {len(recs)} turns, {wall:.1f} s wall (log: {logf.name})")
        for r in recs:
            print(f"   total {r.get('total_ms')} ms | heard: {r.get('transcript')!r} | spoken: {r.get('spoken')}")
    allr = [json.loads(x) for x in log.read_text().splitlines() if json.loads(x).get("tag") == a.tag]
    print(stage_table(allr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
