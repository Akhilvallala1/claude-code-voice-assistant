from __future__ import annotations

import numpy as np
import pytest

from claude_code_voice_assistant.audio.aec import FRAME, SR
from claude_code_voice_assistant.models import ModelManager
from claude_code_voice_assistant.speech.vad import EnergyVAD, FakeVAD, ScriptedVAD
from claude_code_voice_assistant.turn import TurnConfig, TurnStateMachine, UtteranceEnded, UtteranceStarted


def speechlike(seconds: float, seed: int = 0) -> np.ndarray:
    """Amplitude-modulated harmonic signal with syllable-rate envelope (~4 Hz)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * phase) / k for k in range(1, 6))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4 * t)
    return (0.25 * env * x + 0.003 * rng.standard_normal(len(t))).astype(np.float32)


def silence(seconds: float, seed: int = 1) -> np.ndarray:
    return (0.002 * np.random.default_rng(seed).standard_normal(int(seconds * SR))).astype(np.float32)


def segment(audio: np.ndarray, vad) -> list[tuple[float, float]]:
    sm = TurnStateMachine(TurnConfig(endpoint_ms=400, min_speech_ms=120))
    sm.start(0.0)
    segs, start = [], None
    for i in range(len(audio) // FRAME):
        now = (i + 1) * 0.01
        for a in sm.on_frame(vad.is_speech(audio[i * FRAME : (i + 1) * FRAME]), now):
            if isinstance(a, UtteranceStarted):
                start = a.start_time
            elif isinstance(a, UtteranceEnded):
                segs.append((start, a.speech_end))
                sm.on_transcript("", now)  # discard -> listening
    return segs


def test_fake_vad_segments_synthetic_speech():
    audio = np.concatenate([silence(0.5), speechlike(1.2), silence(1.0), speechlike(0.8, 2), silence(1.0)])
    segs = segment(audio, FakeVAD(threshold=0.02))
    assert len(segs) == 2
    (s1, e1), (s2, e2) = segs
    assert s1 == pytest.approx(0.5, abs=0.05) and e1 == pytest.approx(1.7, abs=0.05)
    assert s2 == pytest.approx(2.7, abs=0.05) and e2 == pytest.approx(3.5, abs=0.05)


def test_energy_vad_thresholds():
    v = EnergyVAD(0.05)
    assert not v.is_speech(np.zeros(FRAME, np.float32))
    assert v.is_speech(np.full(FRAME, 0.1, np.float32))
    assert not v.is_speech(np.zeros(0, np.float32))


def test_scripted_vad():
    v = ScriptedVAD([True, False])
    assert [v.is_speech(None), v.is_speech(None), v.is_speech(None)] == [True, False, False]


@pytest.mark.models
def test_real_silero_vad_on_synthetic_audio():
    mm = ModelManager()
    if not mm.is_present("silero-vad"):
        pytest.skip("silero-vad model not downloaded (claude-talk models fetch silero-vad)")
    from claude_code_voice_assistant.speech.vad import SherpaVAD

    vad = SherpaVAD(str(mm.path("silero-vad")))
    audio = np.concatenate([silence(1.0), silence(1.0, 3)])
    assert segment(audio, vad) == []  # silence must not trigger
