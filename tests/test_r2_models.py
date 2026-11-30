"""--run-models: the QA round-2 echo/confirmation scenarios on real Silero VAD + Moonshine STT +
Piper TTS with a speaker->mic loopback (AEC off, gain 0.5). The user's voice is Piper too.

- "Yes, do it." spoken after the confirmation question finished playing allows the tool (NF-01).
- Silence (only Claude's own echo) denies it.
- "Yes, run the tests now." 1 s after Claude's offer is sent to Claude (NF-02).
"""

from __future__ import annotations

import asyncio
import io
import threading
import time

import numpy as np
import pytest

from claude_code_voice_assistant.audio.aec import FRAME, SR, NullEchoCanceller, ReferenceBuffer
from claude_code_voice_assistant.audio.io import PlaybackBuffer
from claude_code_voice_assistant.audio.wavio import StreamResampler, resample
from claude_code_voice_assistant.brain import FakeBrain, FakeReply
from claude_code_voice_assistant.config import Config, turn_timing
from claude_code_voice_assistant.session import SessionOptions, VoiceSession
from claude_code_voice_assistant.turn import TurnConfig

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def engines():
    from claude_code_voice_assistant.models import ModelManager
    from claude_code_voice_assistant.speech import build_engines

    mm = ModelManager()
    for mid in ("piper-lessac-medium", "moonshine-base-en", "silero-vad"):
        if not mm.is_present(mid):
            pytest.skip(f"{mid} not downloaded")
    cfg = Config(headphones=True, tts_model="piper-lessac-medium", stt_model="moonshine-base-en")
    return cfg, build_engines(cfg, mm, log=lambda m: None)


def _say(tts, text: str) -> np.ndarray:
    from claude_code_voice_assistant.bench import synth

    return (0.8 * resample(synth(tts, text), tts.sample_rate, SR)).astype(np.float32)


class Loopback:
    def __init__(self, out_sr: int, ref: ReferenceBuffer, gain: float) -> None:
        self.playback = PlaybackBuffer(out_sr, ref)
        self.gain, self.rs, self.out_n = gain, StreamResampler(out_sr, SR), out_sr // 100
        self.pend = np.zeros(int(0.06 * SR), np.float32)  # 60 ms acoustic delay
        self.user = np.zeros(0, np.float32)
        self.lock, self.stop_ev = threading.Lock(), threading.Event()
        self.rng = np.random.default_rng(3)
        self.latency_ms, self.mic_finished = 0.0, False

    def inject(self, x: np.ndarray) -> None:
        with self.lock:
            self.user = np.concatenate([self.user, x])

    def start(self, cb) -> None:
        self.t = threading.Thread(target=self._run, args=(cb,), daemon=True)
        self.t.start()

    def _run(self, cb) -> None:
        nxt = time.monotonic()
        while not self.stop_ev.is_set():
            self.pend = np.concatenate([self.pend, self.rs.process(self.playback.read(self.out_n))])
            echo, self.pend = self.pend[:FRAME], self.pend[FRAME:]
            echo = np.pad(echo, (0, FRAME - len(echo)))
            with self.lock:
                u, self.user = self.user[:FRAME], self.user[FRAME:]
            u = np.pad(u, (0, FRAME - len(u)))
            cb((u + self.gain * echo + 0.002 * self.rng.standard_normal(FRAME)).astype(np.float32))
            nxt += 0.01
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)

    def stop(self) -> None:
        self.stop_ev.set()
        self.t.join(2)


def _session(engines, brain, **opts):
    cfg, (vad, stt, tts) = engines
    ref = ReferenceBuffer()
    lb = Loopback(tts.sample_rate, ref, 0.5)
    ms, bms = turn_timing(cfg)
    so = SessionOptions(turn=TurnConfig(min_speech_ms=ms, barge_in_ms=bms, endpoint_ms=cfg.endpoint_ms),
                        warmup=False, **opts)
    return VoiceSession(brain, lb, vad, stt, tts, so, aec=NullEchoCanceller(), reference=ref, out=io.StringIO()), lb


async def _quiet(lb, secs, timeout=60.0):
    t0 = time.monotonic()
    while not (not lb.playback.is_playing and lb.playback.last_played_time is not None
               and time.monotonic() - lb.playback.last_played_time >= secs):
        assert time.monotonic() - t0 < timeout
        await asyncio.sleep(0.02)


async def _run(s, driver):
    async def d():
        try:
            await driver()
        finally:
            s.request_stop("test")
    t = asyncio.ensure_future(d())
    res = await asyncio.wait_for(s.run(), 120)
    await t
    return res


@pytest.mark.parametrize("answer", ["Yes, do it.", None])
async def test_spoken_confirmation_real_models(engines, answer):
    tts = engines[1][2]
    reply = FakeReply(["Working on it.\n", "<spoken>", "I deleted the build folder.", "</spoken>"], tools=[(1, "Bash")])
    brain = FakeBrain([reply], delay_s=0.05)
    s, lb = _session(engines, brain, confirm_tools=True, confirm_timeout_s=12.0)

    async def driver():
        lb.inject(_say(tts, "Please delete the build folder."))
        t0 = time.monotonic()
        while not (s._slot is not None and s._slot.prompt_end is not None):
            assert time.monotonic() - t0 < 60
            await asyncio.sleep(0.05)
        await _quiet(lb, 0.8)
        if answer:
            lb.inject(_say(tts, answer))
        while not any(x.startswith("tool:") for x in brain.log):
            await asyncio.sleep(0.05)

    res = await _run(s, driver)
    want = "tool:Bash:allow" if answer else "tool:Bash:deny"
    assert want in brain.log, (brain.log, res.rejected)


async def test_user_repeating_offer_is_sent_real_models(engines):
    tts = engines[1][2]
    offer = "I found three failing tests in calc. Do you want me to run the tests now?"
    brain = FakeBrain([FakeReply(["<spoken>", offer, "</spoken>"]), FakeReply(["<spoken>Running them.</spoken>"])],
                      delay_s=0.05)
    s, lb = _session(engines, brain)

    async def driver():
        lb.inject(_say(tts, "Please check the tests."))
        t0 = time.monotonic()
        while s._replies_finished < 1:
            assert time.monotonic() - t0 < 60
            await asyncio.sleep(0.05)
        await _quiet(lb, 1.0)
        lb.inject(_say(tts, "Yes, run the tests now."))
        while len(brain.sent) < 2 and time.monotonic() - t0 < 60:
            await asyncio.sleep(0.05)

    res = await _run(s, driver)
    assert len(brain.sent) == 2 and "run the tests" in brain.sent[1].lower(), (brain.sent, res.rejected)
