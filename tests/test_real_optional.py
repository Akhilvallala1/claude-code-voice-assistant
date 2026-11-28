"""Opt-in tests against real models (--run-models) and the real Claude Code (--run-live)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from claude_code_voice_assistant.models import DEFAULT_STT, DEFAULT_TTS, ModelManager, find_files


def _need(mid: str):
    mm = ModelManager()
    if not mm.is_present(mid):
        pytest.skip(f"{mid} not downloaded (claude-talk models fetch {mid})")
    spec = mm.spec(mid)
    return spec, mm.path(mid)


@pytest.mark.models
def test_real_tts_streams_first_chunk():
    from claude_code_voice_assistant.speech.tts import SherpaTTS

    spec, path = _need(DEFAULT_TTS)
    tts = SherpaTTS(spec.family, find_files(spec.family, path))
    first = []
    t0 = time.monotonic()
    tts.synthesize("Hello, this is a short test sentence.", lambda c: first.append(time.monotonic() - t0) or True)
    assert first, "no audio produced"
    print(f"{spec.id}: first chunk after {first[0] * 1000:.0f} ms")


@pytest.mark.models
def test_real_stt_on_silence_is_empty():
    from claude_code_voice_assistant.speech.stt import SherpaSTT

    spec, path = _need(DEFAULT_STT)
    stt = SherpaSTT(spec.family, find_files(spec.family, path))
    assert len(stt.transcribe(np.zeros(16000, np.float32)).split()) <= 2


@pytest.mark.live
async def test_live_sdk_brain_roundtrip():
    from claude_code_voice_assistant.brain import BrainOptions, SdkBrain, TextDelta, TurnDone
    from claude_code_voice_assistant.prompts import spoken_system_prompt

    b = SdkBrain(BrainOptions(permission_mode="plan", system_prompt_append=spoken_system_prompt("end")))
    await b.connect()
    try:
        evs = [e async for e in b.send("Reply with a one-word greeting.")]
    finally:
        await b.close()
    assert isinstance(evs[-1], TurnDone) and not evs[-1].is_error
    text = "".join(e.text for e in evs if isinstance(e, TextDelta))
    assert "<spoken>" in text.lower()


def _utterance(text: str, tail_s: float = 0.4):
    from claude_code_voice_assistant.audio.wavio import resample
    from claude_code_voice_assistant.bench import make_tts, synth

    mm = ModelManager()
    if not mm.is_present("piper-lessac-medium"):
        pytest.skip("piper-lessac-medium not downloaded")
    tts = make_tts(mm, "piper-lessac-medium", 2)
    x = resample(synth(tts, text), tts.sample_rate, 16000).astype(np.float32)
    return np.concatenate([np.zeros(4800, np.float32), x, np.zeros(int(tail_s * 16000), np.float32)])


@pytest.mark.models
@pytest.mark.parametrize("mid", ["moonshine-tiny-en", "moonshine-base-en", "whisper-tiny-en", "whisper-base-en",
                                 "streaming-zipformer"])
def test_real_stt_transcribes_tts_speech(mid):
    from claude_code_voice_assistant.bench import wer
    from claude_code_voice_assistant.speech import make_stt

    spec, path = _need(mid)
    stt = make_stt(spec.family, find_files(spec.family, path))
    x = _utterance("what is the capital of france", tail_s=0.3)
    hyp = stt.transcribe(x)
    assert wer("what is the capital of france", hyp) <= 0.2, hyp
    assert "france" in hyp.lower()  # regression: the streaming model dropped the last word with short padding


@pytest.mark.models
def test_real_streaming_stt_incremental_matches_oneshot():
    from claude_code_voice_assistant.speech import make_stt

    spec, path = _need("streaming-zipformer")
    stt = make_stt(spec.family, find_files(spec.family, path))
    x = _utterance("list the python files in this folder", tail_s=0.3)
    one = stt.transcribe(x)
    stt.begin()
    for k in range(0, len(x), 640):
        stt.feed(x[k:k + 640])
    t0 = time.monotonic()
    inc = stt.end()
    assert inc == one and "folder" in inc.lower()
    assert time.monotonic() - t0 < 0.5


@pytest.mark.models
def test_real_vad_detects_tts_speech():
    from claude_code_voice_assistant.speech.vad import SherpaVAD

    _, path = _need("silero-vad")
    vad = SherpaVAD(str(path))
    x = _utterance("hello there", tail_s=0.5)
    flags = [vad.is_speech(x[k:k + 160]) for k in range(0, len(x) - 160, 160)]
    assert not any(flags[:20]) and any(flags) and not flags[-1]


@pytest.mark.models
@pytest.mark.parametrize("mid", ["piper-lessac-medium", "piper-amy-low", "kokoro-en"])
def test_real_tts_all_voices_produce_audio(mid):
    from claude_code_voice_assistant.bench import make_tts, synth

    _need(mid)
    tts = make_tts(ModelManager(), mid, 2)
    x = synth(tts, "Two plus two is four.")
    assert len(x) > 0.5 * tts.sample_rate and float(np.abs(x).max()) > 0.05
