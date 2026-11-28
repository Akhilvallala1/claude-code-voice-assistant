"""Capture-path STT bench: 48 kHz stereo noisy mic audio -> MicConverter -> real VAD + turn
state machine + preroll + gain (the session's own capture code) -> STT. Reports WER and
utterance splits per model, for the old and new capture settings.

    python scripts/stt_capture_bench.py --out /tmp/ccva-bench [--models moonshine-base-en,...]
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _simaudio as sa  # noqa: E402

from claude_code_voice_assistant.audio.io import MicConverter  # noqa: E402
from claude_code_voice_assistant.bench import wer  # noqa: E402
from claude_code_voice_assistant.brain import FakeBrain  # noqa: E402
from claude_code_voice_assistant.models import ModelManager, find_files  # noqa: E402
from claude_code_voice_assistant.session import SessionOptions, VoiceSession  # noqa: E402
from claude_code_voice_assistant.speech import make_stt  # noqa: E402
from claude_code_voice_assistant.speech.vad import SherpaVAD  # noqa: E402
from claude_code_voice_assistant.turn import TurnConfig  # noqa: E402

PHRASES = [
    (["Is a project available,", "list the files."], "is a project available list the files"),
    (["Is a project available?"], "is a project available"),
    (["List the files."], "list the files"),
    (["What does this project do?"], "what does this project do"),
    (["How many python files are there?"], "how many python files are there"),
    (["Open the readme", "and tell me what it says."], "open the readme and tell me what it says"),
    (["Which file has the main function?"], "which file has the main function"),
    (["Stop, list the files instead."], "stop list the files instead"),
]
VOICES = [("kokoro-en", 0), ("kokoro-en", 3), ("kokoro-en", 6), ("kokoro-en", 9),
          ("piper-lessac-medium", 0), ("piper-amy-low", 0)]
SETTINGS = {
    "old": dict(preroll_ms=250, normalize_gain=False, turn=TurnConfig(min_speech_ms=120, endpoint_ms=350)),
    "new": dict(preroll_ms=400, normalize_gain=True, turn=TurnConfig(min_speech_ms=450, endpoint_ms=600,
                                                                     barge_in_ms=500)),
    "new-nogain": dict(preroll_ms=400, normalize_gain=False, turn=TurnConfig(min_speech_ms=450, endpoint_ms=600,
                                                                             barge_in_ms=500)),
}


def make_clips(mm: ModelManager) -> list[tuple[str, np.ndarray]]:
    clips = []
    for k, (mid, sid) in enumerate(VOICES):
        tts = sa.load_tts(mm, mid, sid)
        for j, (pieces, ref) in enumerate(PHRASES):
            x = sa.speech_with_pauses(tts, pieces, pause_s=0.45)
            peak = [0.05, 0.12, 0.3][(k + j) % 3]  # quiet, normal, loud mics
            x = np.concatenate([sa.silence48(0.6), sa.set_peak(x, peak), sa.silence48(1.2)])
            clips.append((ref, sa.to_stereo_mic(x, noise_rms=0.002, seed=k * 100 + j)))
    return clips


def capture(clip48: np.ndarray, vad_path: str, opts: dict) -> list[np.ndarray]:
    """Run the session's real capture path and return the audio of every released utterance."""
    got: list[np.ndarray] = []

    async def run():
        vad = SherpaVAD(vad_path)
        s = VoiceSession(FakeBrain(), None, vad, None, None, SessionOptions(warmup=False, quiet=True, **opts),
                         out=io.StringIO())

        async def fake_transcribe(utt_id, audio):
            got.append(audio)
            s._handle(s.sm.on_transcript("", s.clock()))

        s._transcribe = fake_transcribe
        s.sm.start(0.0)
        conv = MicConverter(sa.MIC_SR)
        t = 0.0
        for i in range(0, len(clip48) - 480 + 1, 480):
            for f in conv.process(clip48[i:i + 480]):
                t += 0.01
                s.process_frame(f, t)
            await asyncio.sleep(0)
        await asyncio.sleep(0)
    asyncio.run(run())
    return got


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/ccva-capture-bench")
    ap.add_argument("--models", default="moonshine-base-en,moonshine-tiny-en,whisper-tiny-en,whisper-base-en")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--settings", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mm = ModelManager()
    vad_path = str(mm.ensure("silero-vad", quiet=True))
    clips = make_clips(mm)
    from claude_code_voice_assistant.audio.gain import normalize_gain

    results = {}
    for setting, opts in SETTINGS.items():
        if a.settings and setting not in a.settings.split(","):
            continue
        caps = [(ref, capture(c, vad_path, opts)) for ref, c in clips]
        splits = sum(1 for _, u in caps if len(u) != 1)
        for mid in a.models.split(","):
            spec = mm.spec(mid)
            stt = make_stt(spec.family, find_files(spec.family, mm.ensure(mid, quiet=True)), num_threads=a.threads)
            stt.transcribe(np.zeros(8000, np.float32))
            ws, lats, rows = [], [], []
            for ref, utts in caps:
                hyps = []
                for u in utts:
                    if opts["normalize_gain"]:
                        u = normalize_gain(u)
                    t0 = time.perf_counter()
                    hyps.append(stt.transcribe(u, 16000))
                    lats.append((time.perf_counter() - t0) * 1000)
                hyp = " ".join(hyps)
                w = wer(ref, hyp)
                ws.append(w)
                rows.append({"ref": ref, "hyp": hyp, "wer": round(w, 3), "utts": len(utts)})
            r = {"wer": round(statistics.mean(ws), 4), "lat_median_ms": round(statistics.median(lats), 1),
                 "splits": splits, "n": len(caps), "rows": rows}
            results[f"{setting}/{mid}"] = r
            print(f"{setting:4s} {mid:20s} WER {r['wer'] * 100:5.1f}%  decode {r['lat_median_ms']:6.0f} ms  "
                  f"splits {splits}/{len(caps)}", flush=True)
    (out / "capture_bench.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {out / 'capture_bench.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
