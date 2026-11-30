"""`claude-talk bench`: measure STT accuracy/latency and TTS first-chunk latency on this machine.

Test utterances are synthesized with the local TTS voices and cached under the
cache dir (never in the repo). STT latency is the time spent AFTER the end of
the utterance: for offline models that is the whole decode of the segment; for
the streaming zipformer the audio is fed while "speaking" (10 ms chunks) and
only the final flush is timed.
"""

from __future__ import annotations

import json
import os
import platform
import re
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio.wavio import read_wav, resample, write_wav
from .models import REGISTRY, ModelManager, cache_dir, find_files

PROMPTS = [
    "what is two plus two",
    "list the python files in this folder",
    "explain what this function does in one sentence",
    "how many lines are in the readme",
    "what time zone am i in",
    "stop talking and wait for me",
]
BENCH_VOICES = ("piper-lessac-medium", "piper-amy-low", "kokoro-en")
SR = 16000

_NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
        "8": "eight", "9": "nine", "10": "ten"}


def normalize(text: str) -> list[str]:
    t = text.lower().replace("'", "").replace("+", " plus ").replace("read me", "readme")
    words = re.findall(r"[a-z0-9]+", t)
    return [_NUM.get(w, w) for w in words]


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def cpu_desc() -> str:
    return f"{os.cpu_count()} vCPU {platform.machine()}, CPU only"


def make_tts(mm: ModelManager, mid: str, threads: int):
    from .speech.tts import SherpaTTS

    spec = mm.spec(mid)
    return SherpaTTS(spec.family, find_files(spec.family, mm.ensure(mid, quiet=True)), num_threads=threads)


def synth(tts, text: str) -> np.ndarray:
    parts: list[np.ndarray] = []
    def keep(c: np.ndarray) -> bool:
        parts.append(c)
        return True

    tts.synthesize(text, keep)
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def make_utterances(mm: ModelManager, out_dir: Path, voices=BENCH_VOICES, prompts=PROMPTS,
                    lead_s: float = 0.3, tail_s: float = 0.4) -> list[tuple[str, Path]]:
    """16 kHz wavs: lead silence + speech + tail silence (the endpoint silence the STT also sees live)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out: list[tuple[str, Path]] = []
    for v in voices:
        tts = None
        for i, p in enumerate(prompts):
            path = out_dir / f"{v}-{i}-tail{int(tail_s * 1000)}.wav"
            if not path.exists():
                tts = tts or make_tts(mm, v, 2)
                x = resample(synth(tts, p), tts.sample_rate, SR)
                x = np.concatenate([np.zeros(int(lead_s * SR), np.float32), x.astype(np.float32),
                                    np.zeros(int(tail_s * SR), np.float32)])
                write_wav(path, x, SR)
            out.append((p, path))
    return out


def bench_stt(mm: ModelManager, ids: list[str], utts, threads: int, repeats: int = 1) -> list[dict]:
    from .speech import make_stt

    rows = []
    for mid in ids:
        spec = mm.spec(mid)
        t0 = time.perf_counter()
        stt = make_stt(spec.family, find_files(spec.family, mm.ensure(mid, quiet=True)), num_threads=threads)
        load = time.perf_counter() - t0
        stt.transcribe(np.zeros(SR // 2, np.float32))  # warm-up
        lats, wers, rtfs, samples = [], [], [], []
        for ref, path in utts:
            x, sr = read_wav(path)
            for _ in range(repeats):
                if getattr(stt, "streaming", False):
                    stt.begin()
                    t_feed = time.perf_counter()
                    for k in range(0, len(x), 160):
                        stt.feed(x[k:k + 160], SR)
                    feed = time.perf_counter() - t_feed
                    t1 = time.perf_counter()
                    hyp = stt.end(SR)
                    lat = time.perf_counter() - t1
                    rtfs.append((feed + lat) / (len(x) / SR))
                else:
                    t1 = time.perf_counter()
                    hyp = stt.transcribe(x, SR)
                    lat = time.perf_counter() - t1
                    rtfs.append(lat / (len(x) / SR))
                lats.append(lat * 1000)
            wers.append(wer(ref, hyp))
            samples.append({"ref": ref, "hyp": hyp})
        rows.append({"id": mid, "size_mb": round(spec.size / 1e6, 1), "load_s": round(load, 2),
                     "wer": round(statistics.mean(wers), 3), "lat_median_ms": round(pct(lats, 0.5), 1),
                     "lat_p90_ms": round(pct(lats, 0.9), 1), "rtf": round(statistics.mean(rtfs), 3),
                     "streaming": bool(getattr(stt, "streaming", False)), "samples": samples})
    return rows


TTS_SENTENCE = "Two plus two is four, and that is the whole answer."


def bench_tts(mm: ModelManager, ids: list[str], threads: int, repeats: int = 5) -> list[dict]:
    rows = []
    for mid in ids:
        t0 = time.perf_counter()
        tts = make_tts(mm, mid, threads)
        load = time.perf_counter() - t0
        synth(tts, "Ready.")  # warm-up
        firsts, rtfs = [], []
        for _ in range(repeats):
            first: list[float] = []
            n = [0]
            t1 = time.perf_counter()

            def cb(c, first=first, n=n, t1=t1):
                if not first:
                    first.append(time.perf_counter() - t1)
                n[0] += len(c)
                return True

            tts.synthesize(TTS_SENTENCE, cb)
            total = time.perf_counter() - t1
            firsts.append(first[0] * 1000)
            rtfs.append(total / (n[0] / tts.sample_rate))
        rows.append({"id": mid, "sample_rate": tts.sample_rate, "load_s": round(load, 2),
                     "first_chunk_median_ms": round(pct(firsts, 0.5), 1), "first_chunk_p90_ms": round(pct(firsts, 0.9), 1),
                     "rtf": round(statistics.mean(rtfs), 3)})
    return rows


def run(stt_ids: list[str] | None = None, tts_ids: list[str] | None = None, threads: int = 2,
        model_dir: str | None = None, json_out: str | None = None, repeats: int = 3) -> dict:
    mm = ModelManager(Path(model_dir).expanduser() if model_dir else None)
    stt_ids = stt_ids or [s.id for s in REGISTRY.values() if s.kind == "stt"]
    tts_ids = tts_ids or [s.id for s in REGISTRY.values() if s.kind == "tts"]
    utts = make_utterances(mm, cache_dir() / "bench")
    res: dict[str, Any] = {"machine": cpu_desc(), "threads": threads, "utterances": len(utts),
           "stt": bench_stt(mm, stt_ids, utts, threads, repeats) if stt_ids != ["none"] else [],
           "tts": bench_tts(mm, tts_ids, threads) if tts_ids != ["none"] else []}
    print(f"machine: {res['machine']}, threads per model: {threads}, {len(utts)} utterances x {repeats}")
    if res["stt"]:
        print(f"\n{'STT':26s} {'WER':>6s} {'post-end med':>13s} {'p90':>8s} {'RTF':>6s} {'MB':>6s}")
        for r in res["stt"]:
            print(f"{r['id']:26s} {r['wer'] * 100:5.1f}% {r['lat_median_ms']:10.0f} ms {r['lat_p90_ms']:5.0f} ms "
                  f"{r['rtf']:6.3f} {r['size_mb']:6.1f}")
    if res["tts"]:
        print(f"\n{'TTS':26s} {'first chunk med':>16s} {'p90':>8s} {'RTF':>6s}")
        for r in res["tts"]:
            print(f"{r['id']:26s} {r['first_chunk_median_ms']:13.0f} ms {r['first_chunk_p90_ms']:5.0f} ms {r['rtf']:6.3f}")
    if json_out:
        Path(json_out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
