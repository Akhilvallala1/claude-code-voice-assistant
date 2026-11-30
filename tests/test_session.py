from __future__ import annotations

import asyncio
import io

import numpy as np

from claude_code_voice_assistant.audio.aec import SR, ReferenceBuffer
from claude_code_voice_assistant.audio.io import FileAudioIO, NullAudioIO
from claude_code_voice_assistant.audio.wavio import read_wav, write_wav
from claude_code_voice_assistant.brain import FakeBrain, FakeReply
from claude_code_voice_assistant.session import SessionOptions, VoiceSession
from claude_code_voice_assistant.speech import EnergyVAD, FakeSTT, FakeTTS
from claude_code_voice_assistant.turn import TurnConfig


def reader(lines):
    it = iter(lines)
    return lambda: next(it, None)


def make_session(brain, audio, **opts):
    tts = FakeTTS(16000)
    so = SessionOptions(warmup=False, quiet=False, **opts)
    out = io.StringIO()
    s = VoiceSession(brain, audio, EnergyVAD(0.02), FakeSTT(["first question", "the second question"]), tts, so,
                     reference=getattr(audio.playback, "reference", None), out=out)
    return s, tts, out


async def test_text_mode_speaks_only_spoken_tag_sentence_by_sentence(tmp_path):
    reply = FakeReply(["Here is the plan:\n\n```py\nprint(1)\n```\n", "<spo", "ken>I found the bug. ",
                       "It was a typo in the parser.</spo", "ken>"], tools=[(0, "Read")])
    brain = FakeBrain([reply])
    wav = tmp_path / "out.wav"
    audio = NullAudioIO(16000, wav, ReferenceBuffer(), realtime=False)
    s, tts, out = make_session(brain, audio)
    res = await asyncio.wait_for(s.run(reader(["find the bug", "goodbye"])), 10)
    assert res.reason == "end_phrase"
    assert brain.sent == ["find the bug"]
    assert [x for x in tts.spoken if x != "On it."] == ["I found the bug.", "It was a typo in the parser."]  # tool status is not spoken by default
    assert "[tool: Read]" in out.getvalue()
    assert res.session_id == "fake-session-0001"
    text = out.getvalue()
    assert "print(1)" in text and "I found the bug." in text and "<spoken>" not in text
    data, sr = read_wav(wav)
    assert sr == 16000 and len(data) > 0
    assert res.latency["turns"] == 1


async def test_text_mode_backup_filter_when_tag_missing(tmp_path):
    brain = FakeBrain([FakeReply(["# Title\n", "Changed `a.py`. ", "See https://x.y/z. ", "All good now. More. More."])])
    audio = NullAudioIO(16000, None, realtime=False)
    s, tts, _ = make_session(brain, audio, max_backup_sentences=2)
    await asyncio.wait_for(s.run(reader(["status?"])), 10)
    assert tts.spoken == ["Title.", "Changed a file."]  # CT-19: paths become "a file"


async def test_text_mode_nothing_speakable(tmp_path):
    brain = FakeBrain([FakeReply(["```\nonly code\n```"])])
    s, tts, _ = make_session(brain, NullAudioIO(16000, None, realtime=False))
    await asyncio.wait_for(s.run(reader(["code please"])), 10)
    assert tts.spoken == ["I replied on screen."]


def _speechlike(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def _barge_wav(tmp_path):
    z = lambda s: np.zeros(int(s * SR), np.float32)  # noqa: E731
    mic = np.concatenate([z(0.3), _speechlike(0.6), z(1.5), _speechlike(0.6), z(3.0)])
    wav = tmp_path / "mic.wav"
    write_wav(wav, mic, SR)
    return wav


async def _run_barge(tmp_path, first_reply):
    brain = FakeBrain([first_reply, FakeReply(["<spoken>Short second answer.</spoken>"])], delay_s=0.02)
    audio = FileAudioIO(_barge_wav(tmp_path), 16000, tmp_path / "out.wav", ReferenceBuffer(), realtime=True,
                        trailing_silence_s=8)
    tc = TurnConfig(endpoint_ms=450, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=120)
    s, tts, out = make_session(brain, audio, turn=tc, exit_after_reply=True)
    res = await asyncio.wait_for(s.run(), 30)
    return brain, tts, out, res, s


async def test_wav_mode_barge_in_while_streaming_interrupts_drains_and_resends(tmp_path):
    # the brain is still streaming (about 4 s of deltas) when the user barges in at about 2.7 s
    first = FakeReply(["<spoken>This answer starts right away. ", "It keeps going for a while. "]
                      + ["and on "] * 200 + ["</spoken>"])
    brain, tts, out, res, s = await _run_barge(tmp_path, first)
    # barge-in before any reply audio: the earlier words are carried into the new request
    assert len(brain.sent) == 2 and brain.sent[1].endswith("the second question")
    log = brain.log
    assert log.index("interrupt") < log.index("drained") < log.index("send:" + brain.sent[1])
    assert "[interrupted]" in out.getvalue()
    assert tts.spoken[-1] == "Short second answer."
    assert res.reason == "wav_done"
    assert s.result.transcripts == ["first question", "the second question"]


async def test_wav_mode_barge_in_during_playout_after_stream_finished(tmp_path):
    # streaming finished quickly; only the audio is still playing: stop playback, nothing to interrupt
    long_spoken = " ".join(["This is a long spoken answer that keeps going."] * 6)
    brain, tts, out, res, s = await _run_barge(tmp_path, FakeReply(["<spoken>", long_spoken, "</spoken>"]))
    assert brain.sent == ["first question", "the second question"]
    assert brain.interrupts == 0
    assert tts.spoken[-1] == "Short second answer."
    assert res.reason == "wav_done"


async def test_wav_mode_no_speech_exits(tmp_path):
    wav = tmp_path / "silent.wav"
    write_wav(wav, np.zeros(SR // 2, np.float32), SR)
    audio = FileAudioIO(wav, 16000, None, realtime=False, trailing_silence_s=0.2)
    s, _, _ = make_session(FakeBrain(), audio, exit_after_reply=True)
    res = await asyncio.wait_for(s.run(), 10)
    assert res.reason == "wav_done_no_speech"


class _SlowFirstSTT(FakeSTT):
    def transcribe(self, samples, sample_rate=16000):
        if not self.calls:
            import time
            time.sleep(1.5)
        return super().transcribe(samples, sample_rate)


async def test_filler_while_stt_pending_in_thinking_still_sends_request(tmp_path):
    # P1 regression: user ends N, STT for N is slow, a filler is spoken meanwhile
    z = lambda s: np.zeros(int(s * SR), np.float32)  # noqa: E731
    mic = np.concatenate([z(0.3), _speechlike(0.6), z(0.6), _speechlike(0.5), z(4.0)])
    wav = tmp_path / "mic.wav"
    write_wav(wav, mic, SR)
    brain = FakeBrain([FakeReply(["<spoken>Here you go.</spoken>"])], delay_s=0.02)
    audio = FileAudioIO(wav, 16000, tmp_path / "out.wav", ReferenceBuffer(), realtime=True, trailing_silence_s=4)
    tc = TurnConfig(endpoint_ms=450, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=120)
    so = SessionOptions(warmup=False, quiet=False, turn=tc, exit_after_reply=True)
    s = VoiceSession(brain, audio, EnergyVAD(0.02), _SlowFirstSTT(["list the files", "okay"]), FakeTTS(16000), so,
                     reference=audio.playback.reference, out=io.StringIO())
    await asyncio.wait_for(s.run(), 30)
    assert brain.sent == ["list the files"]
    assert brain.interrupts == 0


async def test_rejected_barge_from_thinking_sends_carry_safety_net():
    s, _, _ = make_session(FakeBrain(), NullAudioIO(16000, None, realtime=False))
    from claude_code_voice_assistant.turn import State, UtteranceDiscarded
    sent = []
    s._start_reply = sent.append
    s.sm.state = State.THINKING
    s._carry = "list the files"
    s._handle([UtteranceDiscarded("filler", tentative=True)])
    assert sent == ["list the files"] and s._carry == ""
    s._reply_active = True
    s._carry = "more"
    s._handle([UtteranceDiscarded("filler", tentative=True)])
    assert sent == ["list the files"]  # reply active: nothing extra sent
