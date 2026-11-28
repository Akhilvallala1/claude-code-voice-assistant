"""Regression tests for bugs and features found while running real models (stage 3)."""

from __future__ import annotations

import asyncio
import io

import numpy as np
import pytest

from claude_code_voice_assistant.audio.aec import SR, ReferenceBuffer
from claude_code_voice_assistant.audio.io import FileAudioIO
from claude_code_voice_assistant.audio.wavio import write_wav
from claude_code_voice_assistant.bench import normalize, pct, wer
from claude_code_voice_assistant.brain import FakeBrain, FakeReply
from claude_code_voice_assistant.cli import parse
from claude_code_voice_assistant.models import REGISTRY, find_files
from claude_code_voice_assistant.session import SessionOptions, VoiceSession
from claude_code_voice_assistant.speech import EnergyVAD, FakeTTS
from claude_code_voice_assistant.speech.tts import tts_version_problem
from claude_code_voice_assistant.text.splitter import SentenceSplitter
from claude_code_voice_assistant.turn import TurnConfig


def test_sherpa2_has_no_espeak_frontend_detected():
    # sherpa-onnx 2.x silently produced 0 samples for Piper/Kokoro text
    assert tts_version_problem("2.0.3") and "sherpa-onnx<2" in tts_version_problem("2.0.3")
    assert tts_version_problem("1.13.8") is None
    assert tts_version_problem("weird") is None


def test_pyproject_pins_sherpa_below_2():
    from pathlib import Path

    txt = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    assert '"sherpa-onnx>=1.12.0,<2"' in txt


def test_streaming_zipformer_layout(tmp_path):
    for n in ["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"]:
        (tmp_path / n).write_text("x")
    f = find_files("zipformer-streaming", tmp_path)
    assert f["joiner"].endswith("joiner.onnx")
    d2 = tmp_path / "b"
    d2.mkdir()
    for n in ["encoder-epoch-99-avg-1.onnx", "encoder-epoch-99-avg-1.int8.onnx", "decoder-epoch-99-avg-1.onnx",
              "joiner-epoch-99-avg-1.int8.onnx", "joiner-epoch-99-avg-1.onnx", "tokens.txt"]:
        (d2 / n).write_text("x")
    f = find_files("zipformer-streaming", d2)
    assert "int8" in f["encoder"] and "int8" in f["joiner"]
    assert REGISTRY["streaming-zipformer"].kind == "stt"


def test_moonshine_2026_layout(tmp_path):
    for n in ["encoder_model.ort", "decoder_model_merged.ort", "tokens.txt"]:
        (tmp_path / n).write_text("x")
    f = find_files("moonshine", tmp_path)
    assert f["encoder"].endswith("encoder_model.ort") and f["decoder"].endswith("decoder_model_merged.ort")


def test_cli_stt_alias_and_bench_subcommand():
    ns = parse(["--stt", "streaming-zipformer", "--tts", "piper-amy-low"])
    assert ns.stt_model == "streaming-zipformer" and ns.tts_model == "piper-amy-low"
    ns = parse(["bench", "--stt", "moonshine-tiny-en", "--tts", "none"])
    assert ns.command == "bench" and ns.bench_stt == ["moonshine-tiny-en"] and ns.bench_tts == ["none"]


def test_wer_normalization():
    assert wer("what is two plus two", "What is 2+2?") == 0
    assert wer("how many lines are in the readme", "How many lines are in the read me?") == 0
    assert wer("a b c d", "a x c") == pytest.approx(0.5)
    assert normalize("I'm") == ["im"]
    assert pct([1, 2, 3, 4], 0.5) == pytest.approx(2.5)


def test_first_clause_flush():
    sp = SentenceSplitter(first_clause_chars=12)
    assert sp.feed("Sure, two plus two") == []  # comma too early
    assert sp.feed(" is four, and that") == ["Sure, two plus two is four,"]
    assert sp.feed(" is all, really. Done.") == ["and that is all, really."]
    assert sp.flush() == ["Done."]
    sp = SentenceSplitter(first_clause_chars=5)
    assert sp.feed("It costs 1,000") == []  # "1,000" is not a clause boundary
    assert sp.feed(" dollars.") == []
    assert sp.flush() == ["It costs 1,000 dollars."]


class FakeStreamingSTT:
    streaming = True

    def __init__(self):
        self.log: list[str] = []
        self.fed = 0

    def begin(self):
        self.log.append("begin")
        self.fed = 0

    def feed(self, samples, sample_rate=16000):
        self.fed += len(samples)

    def end(self, sample_rate=16000):
        self.log.append(f"end:{self.fed}")
        return "streamed words"

    def cancel(self):
        self.log.append("cancel")

    def transcribe(self, samples, sample_rate=16000):
        raise AssertionError("streaming STT must not be re-decoded at the endpoint")


async def test_session_streams_audio_to_streaming_stt(tmp_path):
    t = np.arange(int(0.8 * SR)) / SR
    speech = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    mic = np.concatenate([np.zeros(SR // 2, np.float32), speech, np.zeros(SR, np.float32)])
    wav = tmp_path / "mic.wav"
    write_wav(wav, mic, SR)
    stt = FakeStreamingSTT()
    brain = FakeBrain([FakeReply(["<spoken>ok.</spoken>"])], delay_s=0.0)
    audio = FileAudioIO(wav, 16000, None, ReferenceBuffer(), realtime=True, trailing_silence_s=1.0)
    so = SessionOptions(warmup=False, exit_after_reply=True, turn=TurnConfig(endpoint_ms=300))
    s = VoiceSession(brain, audio, EnergyVAD(0.02), stt, FakeTTS(16000), so, out=io.StringIO())
    res = await asyncio.wait_for(s.run(), 20)
    assert brain.sent == ["streamed words"]
    assert stt.log[0] == "begin" and stt.log[1].startswith("end:")
    assert int(stt.log[1][4:]) >= int(0.8 * SR)  # whole utterance (plus preroll and endpoint silence) was fed
    assert res.transcripts == ["streamed words"]
    turn = s.latency.turns[0]
    assert "endpoint" in turn.marks and turn.marks["endpoint"] >= turn.marks["speech_end"]


async def test_barge_in_before_any_audio_carries_the_cut_off_words(tmp_path):
    # endpoint fired during a pause, the user kept talking: the next message must include both parts
    from claude_code_voice_assistant.speech import FakeSTT

    t = np.arange(int(0.6 * SR)) / SR
    sp = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    z = lambda s: np.zeros(int(s * SR), np.float32)  # noqa: E731
    mic = np.concatenate([z(0.3), sp, z(0.45), sp, z(3.0)])
    wav = tmp_path / "mic.wav"
    write_wav(wav, mic, SR)
    slow = FakeReply(["thinking "] * 100 + ["<spoken>late.</spoken>"])
    brain = FakeBrain([slow, FakeReply(["<spoken>Got it.</spoken>"])], delay_s=0.03)
    audio = FileAudioIO(wav, 16000, None, ReferenceBuffer(), realtime=True, trailing_silence_s=3.0)
    tc = TurnConfig(endpoint_ms=300, barge_in_ms=300, min_speech_ms=120)
    so = SessionOptions(warmup=False, exit_after_reply=True, turn=tc)
    s = VoiceSession(brain, audio, EnergyVAD(0.02), FakeSTT(["list the files", "in the source folder"]),
                     FakeTTS(16000), so, out=io.StringIO())
    await asyncio.wait_for(s.run(), 30)
    assert brain.sent[0] == "list the files"
    assert brain.sent[-1] == "list the files in the source folder"


async def test_interrupted_turn_that_never_drains_is_abandoned_and_brain_reset(tmp_path):
    from claude_code_voice_assistant.brain.base import Brain, TextDelta, TurnDone
    from claude_code_voice_assistant.speech import FakeSTT

    class StuckBrain(Brain):
        def __init__(self):
            self.sent, self.resets, self.n = [], 0, 0

        async def connect(self):
            pass

        async def send(self, text):
            self.sent.append(text)
            self.n += 1
            if self.n == 1:
                while True:  # never reaches a result, even after interrupt
                    yield TextDelta("thinking ")
                    await asyncio.sleep(0.05)
            yield TextDelta("<spoken>Fine.</spoken>")
            yield TurnDone("s1")

        async def interrupt(self):
            pass

        async def reset(self):
            self.resets += 1

        async def close(self):
            pass

    t = np.arange(int(0.6 * SR)) / SR
    sp = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    z = lambda s: np.zeros(int(s * SR), np.float32)  # noqa: E731
    wav = tmp_path / "mic.wav"
    write_wav(wav, np.concatenate([z(0.3), sp, z(1.0), sp, z(3.0)]), SR)
    brain = StuckBrain()
    audio = FileAudioIO(wav, 16000, None, ReferenceBuffer(), realtime=True, trailing_silence_s=3.0)
    so = SessionOptions(warmup=False, exit_after_reply=True, drain_timeout_s=0.5,
                        turn=TurnConfig(endpoint_ms=300, barge_in_ms=300))
    s = VoiceSession(brain, audio, EnergyVAD(0.02), FakeSTT(["one more", "two more please"]), FakeTTS(16000), so, out=io.StringIO())
    res = await asyncio.wait_for(s.run(), 30)
    assert brain.resets == 1
    assert brain.sent[-1].endswith("two more please") and res.reason == "wav_done"
