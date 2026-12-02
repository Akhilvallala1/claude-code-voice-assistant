"""R3-04 / R3-12: with AEC on, a quiet user's barge-in (-10 dB under the echo) is sent; the
loopback with no user speech still has 0 self-echo turns. Energy alone never vetoes."""

from __future__ import annotations

import asyncio
import collections
import io

import numpy as np

from claude_code_voice_assistant.audio.aec import FRAME
from claude_code_voice_assistant.brain import FakeBrain, FakeReply
from claude_code_voice_assistant.session import SessionOptions, VoiceSession
from claude_code_voice_assistant.speech import EnergyVAD, FakeSTT, FakeTTS
from claude_code_voice_assistant.turn import TurnConfig
from test_r2_echo_confirm import LoopIO, run_with, speech, wait_for

SAID = ("I looked at the project and found one small Python file. The main function adds two numbers and "
        "returns the result. There are no tests yet, so I would add a small test next.")


class EchoTapIO(LoopIO):
    """LoopIO that also records the echo part of each mic frame (for the stub AEC)."""

    def __init__(self, gain: float) -> None:
        super().__init__(gain)
        self.echoes: collections.deque[np.ndarray] = collections.deque()

    def _run(self, cb) -> None:  # same pacing as LoopIO, but taps the echo
        import time
        nxt = time.monotonic()
        while not self._stop.is_set():
            out = self.playback.read(FRAME)
            with self._lock:
                u = self._user[:FRAME]
                self._user = self._user[FRAME:]
            if len(u) < FRAME:
                u = np.pad(u, (0, FRAME - len(u)))
            e = (self.gain * out).astype(np.float32)
            self.echoes.append(e)
            cb((u + e).astype(np.float32))
            nxt += 0.01
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)


class StubAEC:
    """A converged AEC: removes 99% of the echo, keeps the user's voice."""

    available = True

    def __init__(self, aio: EchoTapIO) -> None:
        self.aio = aio

    def process(self, mic, ref):
        e = self.aio.echoes.popleft() if self.aio.echoes else np.zeros(FRAME, np.float32)
        return (mic - 0.99 * e).astype(np.float32)

    def set_delay_ms(self, ms):
        pass


def aec_session(brain, texts, gain):
    aio = EchoTapIO(gain)
    tc = TurnConfig(endpoint_ms=400, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=200)
    s = VoiceSession(brain, aio, EnergyVAD(0.0015), FakeSTT(list(texts)), FakeTTS(SR := 16000), SessionOptions(
        turn=tc, warmup=False), aec=StubAEC(aio), reference=aio.playback.reference, out=io.StringIO())
    del SR
    return s, aio


async def test_quiet_user_barge_in_with_aec_is_sent():
    long_said = " ".join(f"Part {n}: I looked at the project and found one small Python file and then read it "
                         "twice because the main function adds two numbers and returns the result to the caller."
                         for n in ("one", "two", "three"))
    brain = FakeBrain([FakeReply(["<spoken>", long_said, "</spoken>"]),
                       FakeReply(["<spoken>There are three files.</spoken>"])], delay_s=0.02)
    barge = "Stop, just tell me how many files there are."
    s, aio = aec_session(brain, ["tell me about the project", barge], gain=0.3)
    quiet = 10 ** (-10 / 20) * 0.3 * 0.2 / 0.3  # user ~10 dB below the echo at the mic

    async def driver():
        aio.inject(speech(0.6))
        await wait_for(lambda: aio.playback.is_playing)
        await asyncio.sleep(0.5)
        aio.inject(quiet * speech(1.6))
        try:
            await wait_for(lambda: len(brain.sent) >= 2, 20)
        except AssertionError:
            print("DEBUG", brain.sent, s.result.rejected, s.result.events)
            raise
        await asyncio.sleep(0.3)

    res = await run_with(s, driver)
    aio.stop()
    assert brain.sent == ["tell me about the project", barge], res.rejected


async def test_aec_loopback_without_user_has_no_self_echo_turns():
    brain = FakeBrain([FakeReply(["<spoken>", SAID, "</spoken>"])] * 3, delay_s=0.02)
    echoes = ["I looked at the project", "the main function adds two numbers", "found one small Python file"] * 3
    s, aio = aec_session(brain, ["tell me about the project", *echoes], gain=0.5)

    async def driver():
        aio.inject(speech(0.6))
        await asyncio.sleep(8.0)

    await run_with(s, driver)
    aio.stop()
    assert brain.sent == ["tell me about the project"]


AEC_OK, _ = __import__("claude_code_voice_assistant.audio.aec", fromlist=["x"]).aec_backend_available()


def real_aec_session(brain, texts, gain):
    from claude_code_voice_assistant.audio.aec import WebRtcEchoCanceller
    aio = LoopIO(gain)
    tc = TurnConfig(endpoint_ms=400, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=200)
    s = VoiceSession(brain, aio, EnergyVAD(0.0015), FakeSTT(list(texts)), FakeTTS(16000), SessionOptions(
        turn=tc, warmup=False), aec=WebRtcEchoCanceller(), reference=aio.playback.reference, out=io.StringIO())
    return s, aio


@__import__("pytest").mark.skipif(not AEC_OK, reason="WebRTC AEC backend (livekit) not available")
async def test_quiet_user_barge_in_with_real_aec_at_high_echo_gain_is_sent():
    """R3-04: real WebRTC AEC3, echo gain 2.0, user 10 dB under the echo: the barge-in is sent."""
    long_said = " ".join(f"Part {n}: I looked at the project and found one small Python file and then read it "
                         "twice because the main function adds two numbers and returns the result to the caller."
                         for n in ("one", "two", "three"))
    brain = FakeBrain([FakeReply(["<spoken>", long_said, "</spoken>"]),
                       FakeReply(["<spoken>There are three files.</spoken>"])], delay_s=0.02)
    barge = "Stop, just tell me how many files there are."
    s, aio = real_aec_session(brain, ["tell me about the project", barge], gain=2.0)
    quiet = 10 ** (-10 / 20) * 2.0 * 0.2 / 0.3  # speech() peaks at 0.3, FakeTTS at 0.2

    async def driver():
        aio.inject(speech(0.6))
        await wait_for(lambda: aio.playback.is_playing)
        await asyncio.sleep(1.5)
        aio.inject(quiet * speech(1.6))
        try:
            await wait_for(lambda: len(brain.sent) >= 2, 20)
        except AssertionError:
            print("DEBUG", brain.sent, s.result.rejected, s.result.events)
            raise
        await asyncio.sleep(0.3)

    res = await run_with(s, driver)
    aio.stop()
    assert brain.sent == ["tell me about the project", barge], res.rejected


@__import__("pytest").mark.skipif(not AEC_OK, reason="WebRTC AEC backend (livekit) not available")
@__import__("pytest").mark.parametrize("gain", [0.5, 2.0])
async def test_real_aec_loopback_without_user_has_no_self_echo_turns(gain):
    brain = FakeBrain([FakeReply(["<spoken>", SAID, "</spoken>"])] * 3, delay_s=0.02)
    echoes = ["I looked at the project", "the main function adds two numbers", "found one small Python file"] * 3
    s, aio = real_aec_session(brain, ["tell me about the project", *echoes], gain=gain)

    async def driver():
        aio.inject(speech(0.6))
        await asyncio.sleep(8.0)

    await run_with(s, driver)
    aio.stop()
    assert brain.sent == ["tell me about the project"]
