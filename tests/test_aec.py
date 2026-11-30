from __future__ import annotations

import numpy as np
import pytest

from claude_code_voice_assistant.audio.aec import (
    FRAME,
    NullEchoCanceller,
    ReferenceBuffer,
    aec_backend_available,
    make_echo_canceller,
)
from claude_code_voice_assistant.audio.io import PlaybackBuffer


def test_reference_buffer_frames_and_partial():
    rb = ReferenceBuffer()
    rb.push(np.arange(250, dtype=np.float32))
    assert len(rb) == 1
    f = rb.pop_frame()
    assert np.array_equal(f, np.arange(160, dtype=np.float32))
    rb.push(np.arange(250, 320, dtype=np.float32))
    f2 = rb.pop_frame()
    assert np.array_equal(f2, np.arange(160, 320, dtype=np.float32))
    assert not rb.pop_frame().any()  # empty -> silence


def test_reference_offset_delays_signal():
    rb = ReferenceBuffer(offset_ms=20)
    rb.push(np.ones(FRAME, dtype=np.float32))
    assert not rb.pop_frame().any()
    assert not rb.pop_frame().any()
    assert rb.pop_frame().all()


def test_reference_buffer_bounded_and_clear():
    rb = ReferenceBuffer(max_seconds=0.05)
    rb.push(np.ones(FRAME * 10, dtype=np.float32))
    assert len(rb) == 5 and rb.dropped == 5
    rb.clear()  # CT-09: clear silences but keeps the alignment (length)
    assert len(rb) == 5 and not rb.pop_frame().any()


def test_playback_pushes_exact_written_samples_to_reference():
    rb = ReferenceBuffer()
    pb = PlaybackBuffer(16000, rb)
    sig = np.random.default_rng(1).uniform(-0.5, 0.5, 800).astype(np.float32)
    pb.write(sig[:300])
    pb.write(sig[300:])
    played = np.concatenate([pb.read(160) for _ in range(6)])  # 960 samples, last 160 zero padded
    assert np.allclose(played[:800], sig) and not played[800:].any()
    ref = np.concatenate([rb.pop_frame() for _ in range(6)])
    assert np.allclose(ref, played)


def test_playback_reference_resampled_from_device_rate():
    rb = ReferenceBuffer()
    pb = PlaybackBuffer(24000, rb)
    pb.write(np.ones(2400, dtype=np.float32))
    for _ in range(10):
        pb.read(240)  # 10 ms device blocks
    assert len(rb) in (9, 10)  # ~100 ms of 16 kHz reference


def test_playback_callbacks_and_clear():
    pb = PlaybackBuffer(16000)
    ev = []
    pb.on_start = lambda: ev.append("start")
    pb.on_idle = lambda: ev.append("idle")
    pb.write(np.ones(200, dtype=np.float32))
    assert pb.is_playing
    pb.read(160)
    pb.read(160)
    pb.read(160)
    assert ev == ["start", "idle"] and not pb.is_playing
    pb.write(np.ones(1000, dtype=np.float32))
    pb.read(160)
    pb.clear()
    assert pb.queued_samples == 0 and ev[-1] == "idle"


def test_null_canceller_passthrough():
    x = np.ones(FRAME, dtype=np.float32)
    assert NullEchoCanceller().process(x, x) is x
    assert isinstance(make_echo_canceller(False), NullEchoCanceller)


AEC_OK, _ = aec_backend_available()


@pytest.mark.skipif(not AEC_OK, reason="WebRTC AEC backend (livekit) not available")
def test_webrtc_aec_attenuates_echo_of_reference():
    aec = make_echo_canceller(True, delay_ms=0)
    assert aec.available
    rng = np.random.default_rng(0)
    n = 16000 * 5
    ref = (rng.standard_normal(n) * 0.1).astype(np.float32)
    d = 40 * 16  # 40 ms acoustic path
    echo = np.zeros_like(ref)
    echo[d:] = 0.5 * ref[:-d]
    rb = ReferenceBuffer()
    out = []
    for i in range(0, n - FRAME + 1, FRAME):
        rb.push(ref[i : i + FRAME])  # what the speaker played
        out.append(aec.process(echo[i : i + FRAME], rb.pop_frame()))
    o = np.concatenate(out)
    tail = slice(-16000 * 2, None)
    rms_in = float(np.sqrt(np.mean(echo[: len(o)][tail] ** 2)))
    rms_out = float(np.sqrt(np.mean(o[tail] ** 2)))
    atten_db = 20 * np.log10(rms_in / max(rms_out, 1e-9))
    assert atten_db > 20, f"echo only attenuated by {atten_db:.1f} dB"


@pytest.mark.skipif(not AEC_OK, reason="WebRTC AEC backend (livekit) not available")
def test_webrtc_aec_keeps_near_end_speech_without_far_end():
    aec = make_echo_canceller(True)
    t = np.arange(16000 * 2) / 16000
    near = (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    out = np.concatenate([aec.process(near[i : i + FRAME], np.zeros(FRAME, np.float32))
                          for i in range(0, len(near), FRAME)])
    assert np.sqrt(np.mean(out[-8000:] ** 2)) > 0.05
