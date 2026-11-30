"""Simulated speaker->mic echo loop on the REAL pipeline (Silero VAD + local STT + local TTS).

Reproduces the Mac bug from 0.1.1 ("--headphones" on built-in speakers, AEC off): every block
the session plays is fed back into the microphone after a delay, with room gain, on top of room
noise. The brain is a FakeBrain that returns a LONG markdown answer (headings, table, code) plus
a short <spoken> summary, so the run does not depend on Claude.

PASS only if
  - no echo of Claude's speech is ever sent to the brain (sent == the real user turns),
  - the echo really reached STT (at least one transcript was rejected as "echo"),
  - every string handed to TTS is one of the short summary sentences (no table/heading/code),
  - a real follow-up after the reply is still accepted, and "goodbye" still ends the session.

    python scripts/sim_echo.py --out /tmp/ccva-sim-echo

Writes <out>/sim_echo_log.md, <out>/reply.wav and <out>/mic.wav (never into the repo).
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _simaudio as sa  # noqa: E402

from claude_code_voice_assistant.audio.aec import NullEchoCanceller, ReferenceBuffer  # noqa: E402
from claude_code_voice_assistant.audio.io import MicConverter, PlaybackBuffer  # noqa: E402
from claude_code_voice_assistant.audio.wavio import resample, write_wav  # noqa: E402
from claude_code_voice_assistant.brain import FakeBrain, FakeReply  # noqa: E402
from claude_code_voice_assistant.config import Config, turn_timing  # noqa: E402
from claude_code_voice_assistant.models import ModelManager  # noqa: E402
from claude_code_voice_assistant.session import SessionOptions, VoiceSession  # noqa: E402
from claude_code_voice_assistant.speech import build_engines  # noqa: E402
from claude_code_voice_assistant.text.splitter import SentenceSplitter  # noqa: E402
from claude_code_voice_assistant.turn import State, TurnConfig  # noqa: E402

LONG_BODY = """I'll read the README and summarize the project.

# Veil

Veil is a privacy firewall for computer-use agents.

| metric | value |
|---|---|
| over-masking | 3.1 percent |
| leaked fields | 0 of 412 |
| latency | 38 ms per frame |

## How it works
- Screenshots are intercepted by `veil/proxy.py` before the model sees them.
- Each frame is OCR'd, sensitive regions are detected and masked.
- The masked frame is forwarded; originals never leave the machine.

```python
def mask(frame):
    return redact(frame, detect(frame))
```

## Status
Built for the Meta hackathon; the benchmark runs nightly.
"""
SUMMARY = ("Veil is your privacy firewall for computer-use AI agents, built for the Meta hackathon. "
           "It masks every screenshot before the model sees it, and the details are on screen.")
FOLLOW_REPLY = "<spoken>The over-masking rate is about three percent.</spoken>"
USER = {"q1": "Tell me about this project.", "q2": "What is the over-masking number?", "bye": "Goodbye."}


class EchoLoopIO:
    """AudioIO: real-time paced output; everything played is fed back into the 48 kHz stereo mic
    after ``delay_ms`` with ``gain`` (speaker -> room -> mic), mixed with room noise and scripted user speech."""

    def __init__(self, out_sr: int, reference: ReferenceBuffer, delay_ms: float, gain: float,
                 noise_rms: float = 0.002) -> None:
        self.playback = PlaybackBuffer(out_sr, reference)
        self.out_sr = out_sr
        self.gain = gain
        self._lock = threading.Lock()
        self._user = np.zeros((0, 2), np.float32)
        self._echo_buf = np.zeros(int(delay_ms / 1000 * sa.MIC_SR), np.float32)  # constant delay line
        self._stop = threading.Event()
        self._noise = sa.to_stereo_mic(np.zeros(sa.MIC_SR * 20, np.float32), noise_rms, seed=11)
        self._npos = 0
        self.played: list[np.ndarray] = []
        self.mic: list[np.ndarray] = []
        self.echo_active_s = 0.0

    def say(self, stereo48: np.ndarray) -> float:
        with self._lock:
            self._user = np.concatenate([self._user, stereo48])
            return len(self._user) / sa.MIC_SR

    @property
    def talking(self) -> bool:
        with self._lock:
            return len(self._user) > 0

    def start(self, cb) -> None:
        self._threads = [threading.Thread(target=self._out_run, daemon=True, name="sim-out"),
                         threading.Thread(target=self._mic_run, args=(cb,), daemon=True, name="sim-mic")]
        for t in self._threads:
            t.start()

    def _out_run(self) -> None:
        n = self.out_sr // 100
        nxt = time.monotonic()
        while not self._stop.is_set():
            block = self.playback.read(n)
            self.played.append(block)
            up = resample(block, self.out_sr, sa.MIC_SR).astype(np.float32) * self.gain
            with self._lock:
                self._echo_buf = np.concatenate([self._echo_buf, up])
            nxt += 0.01
            d = nxt - time.monotonic()
            time.sleep(d) if d > 0 else None
            if d <= 0:
                nxt = time.monotonic()

    def _mic_run(self, cb) -> None:
        conv = MicConverter(sa.MIC_SR)
        blk = sa.MIC_SR // 100
        nxt = time.monotonic()
        while not self._stop.is_set():
            x = self._noise[self._npos:self._npos + blk].copy()
            self._npos = (self._npos + blk) % (len(self._noise) - blk)
            with self._lock:
                u, self._user = self._user[:blk], self._user[blk:]
                e, self._echo_buf = self._echo_buf[:blk], self._echo_buf[blk:]
            x[:len(u)] += u
            if len(e):
                if np.any(e):
                    self.echo_active_s += 0.01
                x[:len(e), 0] += e
                x[:len(e), 1] += 0.9 * e
            self.mic.append(x[:, 0].copy())
            for f in conv.process(x):
                cb(f)
            nxt += 0.01
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.monotonic()

    def stop(self) -> None:
        self._stop.set()

    latency_ms = 0.0
    mic_finished = False


class LoggingTTS:
    def __init__(self, tts) -> None:
        self.tts = tts
        self.sample_rate = tts.sample_rate
        self.calls: list[tuple[float, str]] = []

    def synthesize(self, text, on_chunk):
        self.calls.append((time.monotonic(), text))
        self.tts.synthesize(text, on_chunk)


async def wait_for(cond, timeout: float, step: float = 0.02) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        await asyncio.sleep(step)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "ccva-sim-echo"))
    ap.add_argument("--voice", default="kokoro-en", help="user voice (not the assistant's)")
    ap.add_argument("--sid", type=int, default=0)
    ap.add_argument("--delay-ms", type=float, default=120.0)
    ap.add_argument("--gain", type=float, default=0.35, help="speaker->mic gain of the echo")
    ap.add_argument("--no-guard", action="store_true", help="disable the echo guard (shows the 0.1.1 bug)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = Config(headphones=True)
    mm = ModelManager()
    vad, stt, tts = build_engines(cfg, mm, log=lambda m: print(f"[sim] {m}", file=sys.stderr))
    ltts = LoggingTTS(tts)
    utts = sa.load_tts(mm, a.voice, a.sid)
    user = {k: sa.to_stereo_mic(np.concatenate([sa.set_peak(sa.synth48(utts, v), 0.12), sa.silence48(0.05)]), 0.0)
            for k, v in USER.items()}

    replies = [FakeReply([LONG_BODY[:200], LONG_BODY[200:], f"\n<spoken>{SUMMARY}</spoken>"]),
               FakeReply(["Over-masking is 3.1% (see table above).\n", FOLLOW_REPLY])]
    brain = FakeBrain(replies, delay_s=0.02)
    ms, bi = turn_timing(cfg)
    tc = TurnConfig(min_speech_ms=ms, barge_in_ms=bi, endpoint_ms=cfg.endpoint_ms,
                    barge_in_grace_ms=cfg.barge_in_grace_ms, end_phrases=tuple(cfg.end_phrases))
    ref = ReferenceBuffer()
    mic = EchoLoopIO(tts.sample_rate, ref, a.delay_ms, a.gain)
    console = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            console.write(s)
            sys.stdout.write(s)
            return len(s)

        def flush(self):
            sys.stdout.flush()

    so = SessionOptions(turn=tc, first_clause_chars=cfg.first_clause_chars, echo_guard=not a.no_guard)
    s = VoiceSession(brain, mic, vad, stt, ltts, so, aec=NullEchoCanceller(), reference=ref, out=Tee())
    simlog: list = []

    def mark(m):
        simlog.append((time.monotonic(), "SIM", m))

    def listening():
        return s.sm.state is State.LISTENING and not s._reply_active and not mic.talking

    async def timeline():
        await asyncio.sleep(1.5)
        for n, key in enumerate(("q1", "q2"), 1):
            await wait_for(listening, 120)
            await asyncio.sleep(0.8)
            mark(f"user says {USER[key]!r}")
            await asyncio.sleep(mic.say(user[key]) + 0.1)
            await wait_for(lambda n=n: s._replies_finished >= n, 120)
            mark("reply finished playing; echo tail continues")
            await asyncio.sleep(4.0)  # >= 1.5 s tail plus any delayed echo transcripts
        await wait_for(listening, 60)
        await asyncio.sleep(0.8)
        mark("user says 'Goodbye.'")
        await asyncio.sleep(mic.say(user["bye"]) + 4)
        if not s._done.is_set():
            s.request_stop("sim_end")

    async def run():
        task = asyncio.ensure_future(s.run())
        await wait_for(lambda: s.sm.state is not State.IDLE, 120)
        tl = asyncio.ensure_future(timeline())
        try:
            return await asyncio.wait_for(task, 400)
        finally:
            tl.cancel()

    t0 = time.monotonic()
    res = asyncio.run(run())
    mic.stop()
    played = np.concatenate(mic.played) if mic.played else np.zeros(0, np.float32)
    write_wav(out / "reply.wav", played, tts.sample_rate)
    write_wav(out / "mic.wav", np.concatenate(mic.mic) if mic.mic else np.zeros(0, np.float32), sa.MIC_SR)

    # ------------------------------------------------------------------ criteria
    sp = SentenceSplitter(220, first_clause_chars=cfg.first_clause_chars)
    allowed_parts = sp.feed(SUMMARY) + sp.flush() + ["The over-masking rate is about three percent."]
    allowed = " ".join(allowed_parts)
    tts_texts = [t for _, t in ltts.calls if t != "Ready."]
    bad_tts = [t for t in tts_texts if t not in allowed or any(c in t for c in "|#`")]
    echo_rej = [(t, r) for t, r in res.rejected if r == "echo"]
    other_rej = [(t, r) for t, r in res.rejected if r != "echo"]
    expected_sent = [USER["q1"], USER["q2"]]
    from claude_code_voice_assistant.bench import wer
    sent_ok = len(brain.sent) == 2 and all(wer(e, g) <= 0.34 for e, g in zip(expected_sent, brain.sent, strict=False))
    crit = [
        ("Zero self-triggered turns: only the 2 real user turns reached the brain", sent_ok,
         f"sent={brain.sent!r}"),
        ("Echo actually reached STT and was rejected as echo (test is not vacuous)", len(echo_rej) >= 1,
         f"echo rejections={len(echo_rej)}; echo audio in mic {mic.echo_active_s:.1f} s"),
        ("No interrupt caused by echo", brain.interrupts == 0, f"brain.interrupts={brain.interrupts}"),
        ("TTS got only the short summary sentences (no table, heading, code)", not bad_tts and bool(tts_texts),
         f"tts={tts_texts!r}"),
        ("Goodbye ends the session", res.reason == "end_phrase", f"reason={res.reason}"),
    ]
    overall = all(ok for _, ok, _ in crit)
    ev = sorted([(t, k, d) for t, k, d in res.events] + simlog, key=lambda e: e[0])
    (out / "events.json").write_text(json.dumps([(round(t - t0, 2), k, d) for t, k, d in ev], indent=1))
    lines = ["# claude-talk echo-loop simulation (real Silero VAD + STT + TTS, FakeBrain)", "",
             f"- mode: --headphones, AEC off (NullEchoCanceller), echo guard {'OFF' if a.no_guard else 'on'}",
             f"- loopback: speaker -> mic delay {a.delay_ms:.0f} ms, gain {a.gain}, plus room noise; "
             f"user voice `{a.voice}` sid {a.sid}; STT `{cfg.stt_model}`, TTS `{cfg.tts_model}`", "",
             "## Result: " + ("PASS" if overall else "FAIL"), "", "| criterion | result | evidence |", "|---|---|---|"]
    lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {e.replace('|', '/')} |" for n, ok, e in crit]
    lines += ["", "## Rejected transcripts", ""] + [f"- {t!r} ({r})" for t, r in echo_rej + other_rej]
    lines += ["", "## Strings sent to TTS", ""] + [f"- {t - t0:7.2f}s `{x}`" for t, x in ltts.calls]
    lines += ["", "## Timeline", "", "| t (s) | event | detail |", "|---:|---|---|"]
    for t, k, d in ev:
        lines.append(f"| {t - t0:7.2f} | {k} | {str(d).replace(chr(10), ' ').replace('|', '/')[:200]} |")
    lines += ["", "## Console (what the screen showed)", "", "```", console.getvalue().strip(), "```", ""]
    (out / "sim_echo_log.md").write_text("\n".join(lines))
    print("\n".join(lines[:14 + len(crit)]))
    print(f"log: {out / 'sim_echo_log.md'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
