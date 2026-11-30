"""CT-02 probe: transcribe the first N seconds of a wav (N = 5..30 s) with the chunked STT.

Usage: python scripts/qa_sttlen.py --wav speech.wav [--model moonshine-base-en] [--raw]

Prints one line per length: OK (with the word count) or EMPTY. ``--raw`` bypasses
ChunkedSTT to show the underlying model's behavior.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from claude_code_voice_assistant.audio.wavio import read_wav, resample
from claude_code_voice_assistant.models import DEFAULT_STT, ModelManager, find_files
from claude_code_voice_assistant.speech import make_stt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wav", required=True, help="speech recording (any rate), at least 30 s for all lengths")
    ap.add_argument("--model", default=DEFAULT_STT)
    ap.add_argument("--lengths", default="5,8,9,10,11,12,13,14,15,20,25,30")
    ap.add_argument("--raw", action="store_true", help="use the unwrapped model (no chunking)")
    a = ap.parse_args(argv)
    mm = ModelManager()
    spec = mm.spec(a.model)
    stt = make_stt(spec.family, find_files(spec.family, mm.ensure(spec.id)))
    if a.raw and hasattr(stt, "inner"):
        stt = stt.inner
    x, sr = read_wav(a.wav)
    x = resample(x, sr, 16000).astype(np.float32)
    print(f"model={spec.id} chunked={not a.raw} wav_seconds={len(x) / 16000:.1f}")
    empty = 0
    for s in (float(v) for v in a.lengths.split(",")):
        if s * 16000 > len(x):
            print(f"{s:5.1f}s SKIP (wav too short)")
            continue
        text = stt.transcribe(x[: int(s * 16000)])
        ok = bool(text.strip())
        empty += not ok
        print(f"{s:5.1f}s {'OK' if ok else 'EMPTY'} words={len(text.split())} | {text}")
    return 1 if empty else 0


if __name__ == "__main__":
    sys.exit(main())
