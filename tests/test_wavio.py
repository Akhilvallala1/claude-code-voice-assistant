from __future__ import annotations

import wave

import numpy as np
import pytest

from claude_code_voice_assistant.audio.wavio import StreamResampler, frames, read_wav, resample, write_wav


def test_roundtrip(tmp_path):
    x = (0.5 * np.sin(np.linspace(0, 100, 8000))).astype(np.float32)
    p = tmp_path / "a.wav"
    write_wav(p, x, 16000)
    y, sr = read_wav(p)
    assert sr == 16000 and len(y) == len(x)
    assert np.max(np.abs(y - x)) < 1e-3


def test_stereo_is_downmixed(tmp_path):
    p = tmp_path / "s.wav"
    pcm = np.array([[1000, 3000]] * 10, dtype="<i2")
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(pcm.tobytes())
    y, sr = read_wav(p)
    assert sr == 8000 and len(y) == 10
    assert y[0] == pytest.approx(2000 / 32768, abs=1e-4)


def test_write_clips(tmp_path):
    p = tmp_path / "c.wav"
    write_wav(p, np.array([2.0, -2.0], np.float32), 16000)
    y, _ = read_wav(p)
    assert y[0] == pytest.approx(1.0, abs=1e-3) and y[1] == pytest.approx(-1.0, abs=1e-3)


@pytest.mark.parametrize("sr_in,sr_out", [(48000, 16000), (22050, 16000), (8000, 16000), (16000, 16000)])
def test_resample_length_and_tone(sr_in, sr_out):
    t = np.arange(sr_in) / sr_in
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y = resample(x, sr_in, sr_out)
    assert abs(len(y) - sr_out) <= 1
    spec = np.abs(np.fft.rfft(y))
    peak_hz = np.argmax(spec) * sr_out / len(y)
    assert peak_hz == pytest.approx(440, abs=3)


def test_stream_resampler_matches_rate():
    rs = StreamResampler(24000, 16000)
    total = sum(len(rs.process(np.ones(240, np.float32))) for _ in range(100))
    assert abs(total - 16000) <= 2


def test_frames():
    assert [len(f) for f in frames(np.zeros(350), 160)] == [160, 160]
