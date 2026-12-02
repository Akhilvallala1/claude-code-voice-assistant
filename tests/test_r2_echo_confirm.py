"""QA round 2 (b763910): NF-01/NF-02 echo timing, NF-03/NF-04 confirmations, CT-24 voice-path tests.

Voice-path tests use a loopback audio IO (speaker -> mic with a gain) driven in real time, the
energy VAD, FakeSTT and FakeTTS, so the echo guard and the confirmation timing really run."""

from __future__ import annotations

import asyncio
import io
import threading
import time

import numpy as np

from claude_code_voice_assistant.audio.aec import FRAME, SR, NullEchoCanceller, ReferenceBuffer
from claude_code_voice_assistant.audio.io import PlaybackBuffer
from claude_code_voice_assistant.brain import FakeBrain, FakeReply
from claude_code_voice_assistant.session import SessionOptions, VoiceSession
from claude_code_voice_assistant.speech import EnergyVAD, FakeSTT, FakeTTS
from claude_code_voice_assistant.text.slash import is_confirmation, is_denial
from claude_code_voice_assistant.turn import TurnConfig


def speech(secs: float) -> np.ndarray:
    t = np.arange(int(secs * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


class LoopIO:
    """Real-time 10 ms pacing; mic = injected user audio + gain * what the speaker played."""

    def __init__(self, gain: float = 0.0) -> None:
        self.playback = PlaybackBuffer(SR, ReferenceBuffer())
        self.gain = gain
        self._user = np.zeros(0, np.float32)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.latency_ms = 0.0
        self.mic_finished = False

    def inject(self, x: np.ndarray) -> None:
        with self._lock:
            self._user = np.concatenate([self._user, x])

    def start(self, cb) -> None:
        self._t = threading.Thread(target=self._run, args=(cb,), daemon=True)
        self._t.start()

    def _run(self, cb) -> None:
        nxt = time.monotonic()
        while not self._stop.is_set():
            out = self.playback.read(FRAME)
            with self._lock:
                u = self._user[:FRAME]
                self._user = self._user[FRAME:]
            if len(u) < FRAME:
                u = np.pad(u, (0, FRAME - len(u)))
            cb((u + self.gain * out).astype(np.float32))
            nxt += 0.01
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)

    def stop(self) -> None:
        self._stop.set()
        self._t.join(2)


def voice_session(brain, texts, gain=0.0, **opts):
    aio = LoopIO(gain)
    tc = TurnConfig(endpoint_ms=400, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=200)
    so = SessionOptions(turn=tc, warmup=False, **opts)
    s = VoiceSession(brain, aio, EnergyVAD(0.02), FakeSTT(list(texts)), FakeTTS(SR), so,
                     aec=NullEchoCanceller(), reference=aio.playback.reference, out=io.StringIO())
    return s, aio


async def wait_for(cond, timeout=15.0):
    t0 = time.monotonic()
    while not cond():
        assert time.monotonic() - t0 < timeout, "timed out"
        await asyncio.sleep(0.02)


async def wait_quiet(aio, secs):
    """Wait until the speaker has been silent for ``secs`` after its last played frame."""
    await wait_for(lambda: not aio.playback.is_playing and aio.playback.last_played_time is not None
                   and time.monotonic() - aio.playback.last_played_time >= secs)


async def run_with(s, driver, timeout=40):
    async def drive():
        try:
            await driver()
        finally:
            s.request_stop("test_done")
    task = asyncio.ensure_future(drive())
    res = await asyncio.wait_for(s.run(), timeout)
    await task
    return res


def bash_brain():
    reply = FakeReply(["Working on it.\n", "<spoken>", "I deleted the build folder.", "</spoken>"], tools=[(1, "Bash")])
    return FakeBrain([reply], delay_s=0.05)


# ------------------------------------------------------------------ NF-01 voice-path confirmation
async def test_spoken_yes_do_it_after_prompt_playout_allows_tool():
    for after in (0.3, 1.5):
        brain = bash_brain()
        s, aio = voice_session(brain, ["delete the build folder", "Yes, do it."], confirm_tools=True)

        async def driver(after=after, s=s, aio=aio, brain=brain):
            aio.inject(speech(0.6))
            await wait_for(lambda: s._slot is not None and s._slot.prompt_end is not None)
            await wait_quiet(aio, after)
            aio.inject(speech(0.8))
            await wait_for(lambda: any(x.startswith("tool:") for x in brain.log))
            await asyncio.sleep(0.5)

        await run_with(s, driver)
        assert "tool:Bash:allow" in brain.log, (after, brain.log, s.result.rejected)
        assert brain.sent == ["delete the build folder"]


async def test_answer_during_prompt_playout_is_not_accepted():
    """Loopback of the prompt itself (AEC off) while it plays never confirms: deny."""
    brain = bash_brain()
    s, aio = voice_session(brain, ["delete the build folder", "Yes, do it."], confirm_tools=True,
                           confirm_timeout_s=1.5)

    async def driver():
        aio.inject(speech(0.6))
        await wait_for(lambda: s._slot is not None and aio.playback.is_playing)
        aio.inject(speech(0.8))  # starts while the question is still playing
        await wait_for(lambda: any(x.startswith("tool:") for x in brain.log))
        await asyncio.sleep(0.3)

    res = await run_with(s, driver)
    assert "tool:Bash:deny" in brain.log, (brain.log, res.rejected)
    assert any("Cancelled" in x for x in res.spoken)


async def test_silence_denies_and_says_cancelled():
    brain = bash_brain()
    s, aio = voice_session(brain, ["delete the build folder"], confirm_tools=True, confirm_timeout_s=1.0)

    async def driver():
        aio.inject(speech(0.6))
        await wait_for(lambda: any(x.startswith("tool:") for x in brain.log))
        await asyncio.sleep(0.3)

    res = await run_with(s, driver)
    assert "tool:Bash:deny" in brain.log
    assert any(x.startswith("Cancelled") for x in res.spoken)


# ------------------------------------------------------------------ NF-02 user repeats Claude's words
async def test_user_repeating_claude_after_playout_is_sent():
    for after in (1.0, 4.0):
        offer = "I found three failing tests in calc. Do you want me to run the tests now?"
        brain = FakeBrain([FakeReply(["<spoken>", offer, "</spoken>"]),
                           FakeReply(["<spoken>Running them now.</spoken>"])], delay_s=0.02)
        s, aio = voice_session(brain, ["check the tests", "Yes, run the tests now."])

        async def driver(after=after, s=s, aio=aio, brain=brain):
            aio.inject(speech(0.6))
            await wait_for(lambda: s._replies_finished >= 1)
            await wait_quiet(aio, after)
            aio.inject(speech(0.9))
            await wait_for(lambda: len(brain.sent) >= 2)
            await asyncio.sleep(0.2)

        res = await run_with(s, driver)
        assert brain.sent == ["check the tests", "Yes, run the tests now."], (after, res.rejected)


async def test_loopback_echo_without_user_has_no_self_echo_turns():
    """echo_loop-style: the speaker leaks into the mic (gain 0.5, AEC off); STT hears Claude."""
    said = ("I looked at the project and found one small Python file. The main function adds two "
            "numbers and returns the result.")
    brain = FakeBrain([FakeReply(["<spoken>", said, "</spoken>"])] * 3, delay_s=0.02)
    echoes = ["I looked at the project", "the main function adds two numbers", "found one small Python file",
              "adds two numbers and returns the result"] * 3
    s, aio = voice_session(brain, ["tell me about the project", *echoes], gain=0.5)

    async def driver():
        aio.inject(speech(0.6))
        await asyncio.sleep(8.0)

    await run_with(s, driver)
    assert brain.sent == ["tell me about the project"]
    assert brain.interrupts == 0


# ------------------------------------------------------------------ NF-03 one slot per request
async def test_concurrent_confirms_one_yes_approves_only_first():
    from test_qa_regressions import text_session

    s, out = text_session(FakeBrain([]), confirm_tools=True, confirm_timeout_s=1.0)
    s._loop = asyncio.get_running_loop()
    s._tts_q = asyncio.Queue()
    t1 = asyncio.create_task(s.confirm_tool("Write", {"file_path": "README.md"}))
    await asyncio.sleep(0.05)
    t2 = asyncio.create_task(s.confirm_tool("Bash", {"command": "rm -rf ~"}))
    await asyncio.sleep(0.05)
    assert s._slot is not None and s._slot.kind == "tool"
    first = s._slot
    s._confirm.set_result(True)  # the user's single "yes" after hearing the Write question
    r1 = await t1
    await asyncio.sleep(0.05)
    assert s._slot is not None and s._slot is not first  # Bash asked separately, still pending
    r2 = await t2  # no fresh yes: times out
    assert (r1, r2) == (True, False)


async def test_answer_must_start_after_its_question_played():
    from claude_code_voice_assistant.session import ConfirmSlot

    slot = ConfirmSlot(1, "tool", asked_t=10.0)
    assert not slot.answer_ok(11.0)  # still playing
    slot.prompt_end = 12.0
    assert not slot.answer_ok(11.9) and slot.answer_ok(12.0) and slot.answer_ok(15.0)


# ------------------------------------------------------------------ NF-04 strict phrases + expiry
def test_only_explicit_phrases_confirm():
    for t in ("yes, do it", "yes, do it please", "Yes, do it, please."):
        assert is_confirmation(t), t
    for t in ("yeah", "sure", "okay", "ok", "yep", "yup", "yes", "confirm", "go ahead", "Yes, sir.", "yes please"):
        assert not is_confirmation(t), t
    assert is_denial("no") and not is_confirmation("no")


def _reader(lines, delay=0.0):
    it = iter(lines)

    def read():
        x = next(it, None)
        if delay and x is not None:
            time.sleep(delay)
        return x
    return read


async def test_slash_clear_then_okay_does_not_run():
    from test_qa_regressions import text_session

    brain = FakeBrain()
    s, _ = text_session(brain)
    await asyncio.wait_for(s.run(_reader(["slash clear", "okay", None])), 10)
    assert "/clear" not in brain.sent


async def test_slash_clear_yes_runs_and_expired_yes_does_not():
    from test_qa_regressions import text_session

    brain = FakeBrain()
    s, _ = text_session(brain)
    await asyncio.wait_for(s.run(_reader(["slash clear", "yes, do it", None])), 10)
    assert brain.sent == ["/clear"]
    brain2 = FakeBrain()
    s2, out2 = text_session(brain2, confirm_timeout_s=0.3)
    await asyncio.wait_for(s2.run(_reader(["slash clear", "yes", None], delay=0.8)), 10)
    assert "/clear" not in brain2.sent
    assert any(x.startswith("Cancelled") for x in s2.result.spoken)


def test_default_confirm_timeout_is_20s():
    assert SessionOptions().confirm_timeout_s == 20.0
    assert SessionOptions().echo_tail_s == 0.7


async def test_nf07_unlisted_tools_ask():
    from test_qa_regressions import text_session

    s, _ = text_session(FakeBrain([]), confirm_tools=True, confirm_timeout_s=0.3)
    s._loop = asyncio.get_running_loop()
    s._tts_q = asyncio.Queue()
    for name in ("mcp__x__send", "WebFetch", "WebSearch", "Task"):
        assert await s.confirm_tool(name, {}) is False  # asked, no answer -> denied
        assert any("wants to" in x for x in s.result.spoken)
    for name in ("Read", "Grep", "Glob", "LS"):
        assert await s.confirm_tool(name, {}) is True


# ------------------------------------------------------------------ NF-13 / NF-14
async def test_nf13_capped_utterance_is_announced():
    brain = FakeBrain([FakeReply(["<spoken>Okay.</spoken>"])], delay_s=0.02)
    aio = LoopIO(0.0)
    tc = TurnConfig(endpoint_ms=400, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=200,
                    max_utterance_s=2.0)
    s = VoiceSession(brain, aio, EnergyVAD(0.02), FakeSTT(["a very long request", "the rest"]), FakeTTS(SR),
                     SessionOptions(turn=tc, warmup=False), aec=NullEchoCanceller(),
                     reference=aio.playback.reference, out=io.StringIO())

    async def driver():
        aio.inject(speech(3.5))
        await wait_for(lambda: brain.sent)
        await asyncio.sleep(2.0)

    res = await run_with(s, driver)
    assert "I only caught the first 2 seconds." in res.spoken
    assert brain.sent[0] == "a very long request"


def test_nf14_defaults():
    o = SessionOptions()
    assert o.thinking_notice_s == 30.0 and o.turn_timeout_s == 120.0


# ------------------------------------------------------------------ AEC mode: residual energy, no text
class FakeAEC:
    """Cancels ``cancel`` of the (exactly aligned) loopback echo: residual = mic - cancel*gain*ref."""

    available = True

    def __init__(self, gain: float, cancel: float) -> None:
        self.k = gain * cancel

    def process(self, mic, ref):
        return (mic - self.k * ref).astype(np.float32)

    def set_delay_ms(self, ms: int) -> None:
        pass


def aec_session(brain, texts, gain, cancel, **opts):
    aio = LoopIO(gain)
    tc = TurnConfig(endpoint_ms=400, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=200)
    so = SessionOptions(turn=tc, warmup=False, **opts)
    s = VoiceSession(brain, aio, EnergyVAD(0.01), FakeSTT(list(texts)), FakeTTS(SR), so,
                     aec=FakeAEC(gain, cancel), reference=aio.playback.reference, out=io.StringIO())
    return s, aio


def test_residual_ratio_gate_unit():
    s, _ = aec_session(FakeBrain([]), [], 1.0, 0.9)
    for i in range(100):  # 1 s: weak residual (0.02) under a strong far end (0.15)
        s._energy.append((10.0 + i * 0.01, 0.02, 0.15, True, 0.15))
    assert s._aec_residual_low(10.2)[0]  # echo
    for i in range(100):  # user speech: residual as loud as the reference
        s._energy.append((20.0 + i * 0.01, 0.12, 0.15, True, 0.2))
    assert not s._aec_residual_low(20.2)[0]
    assert not s._aec_residual_low(50.0)[0]  # no far end near the onset: never echo


async def test_aec_mode_leaked_echo_rejected_without_text_match():
    """Residual echo is rejected although its STT text matches nothing Claude said: by the weak
    residual (AEC removes 90 %) or, for a poorly converged AEC (60 %), because the speech stops
    as soon as playback pauses."""
    for cancel in (0.9, 0.6):
        await _leak(cancel)


async def _leak(cancel):
    long = " ".join(f"Sentence {i} has exactly fourteen words in it for timing the fake voice reply." for i in range(4))
    brain = FakeBrain([FakeReply(["<spoken>", long, "</spoken>"])] * 2, delay_s=0.01)
    s, aio = aec_session(brain, ["first question"] + ["banana keyboard purple window"] * 10, 1.0, cancel)

    async def driver():
        aio.inject(speech(0.6))
        await wait_for(lambda: s._replies_finished >= 1, 30)
        await asyncio.sleep(1.0)

    res = await run_with(s, driver)
    assert brain.sent == ["first question"], (cancel, res.rejected)
    assert brain.interrupts == 0
    assert [r for _, r in res.rejected if r == "echo"], (cancel, res.rejected)


async def test_aec_mode_user_barge_in_accepted_during_playback():
    long = " ".join(f"Sentence {i} has exactly fourteen words in it for timing the fake voice reply." for i in range(4))
    brain = FakeBrain([FakeReply(["<spoken>", long, "</spoken>"]), FakeReply(["<spoken>Three.</spoken>"])],
                      delay_s=0.01)
    s, aio = aec_session(brain, ["first question", "how many files are there"], 1.0, 0.98)

    async def driver():
        aio.inject(speech(0.6))
        await wait_for(lambda: aio.playback.is_playing and s.sm.state.name == "SPEAKING")
        await asyncio.sleep(0.8)
        aio.inject(speech(1.2))  # the user talks over Claude, no interrupt word
        await wait_for(lambda: len(brain.sent) >= 2, 20)
        await asyncio.sleep(0.3)

    res = await run_with(s, driver)
    assert brain.sent == ["first question", "how many files are there"], res.rejected
    assert "interrupt" in [k for _, k, _ in res.events]
