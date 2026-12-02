"""R3-04: near-end (quiet user) detection next to AEC3 with a linear echo model.

Synthesized audio only. The estimator must (1) flag a quiet near-end talker under strong,
coherent echo, (2) not flag pure echo (delayed, filtered, attenuated reference plus noise),
(3) keep the near-end voice in its output, and (4) stay cheap per 10 ms frame."""

from __future__ import annotations

import time

import numpy as np

from claude_code_voice_assistant.audio.aec import FRAME, SR
from claude_code_voice_assistant.audio.nearend import LinearEchoEstimator

THR = -12.0  # SessionOptions.nearend_echo_ratio_db


def talker(secs: float, seed: int, f0: float) -> np.ndarray:
    """Speech-like: glottal pulse train (wandering pitch) plus breath noise through two formant
    resonators, 4-6 Hz syllables and short pauses. Broadband like real speech."""
    rng = np.random.default_rng(seed)
    n = int(secs * SR)
    t = np.arange(n) / SR
    pitch = f0 * (1 + 0.15 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6)))
    ph = np.cumsum(pitch) / SR
    src = (np.diff(np.floor(ph), prepend=0.0) > 0).astype(np.float64) + 0.05 * rng.standard_normal(n)
    x = src
    for fc, bw in ((rng.uniform(500, 800), 120.0), (rng.uniform(1200, 2200), 200.0)):
        r = np.exp(-np.pi * bw / SR)
        a1, a2 = -2 * r * np.cos(2 * np.pi * fc / SR), r * r
        y = np.zeros(n)
        for i in range(2, n):  # two-pole resonator
            y[i] = x[i] - a1 * y[i - 1] - a2 * y[i - 2]
        x = y
    syl = 0.35 + 0.65 * np.clip(np.sin(2 * np.pi * rng.uniform(4, 6) * t + rng.uniform(0, 6)), 0, None) ** 0.5
    gaps = np.repeat(rng.random(n // 4000 + 1) > 0.15, 4000)[:n]
    x = x * syl * gaps
    return (0.25 * x / (np.sqrt(np.mean(x ** 2)) + 1e-9)).astype(np.float32)


def echo_of(ref: np.ndarray, gain: float, delay_ms: float) -> np.ndarray:
    d = int(delay_ms * SR / 1000)
    ir = np.zeros(d + 400)
    ir[d] = 1.0
    ir[d + 1 : d + 400] = 0.3 * np.random.default_rng(7).standard_normal(399) * np.exp(-np.arange(399) / 80)
    return (gain * np.convolve(ref, ir)[: len(ref)]).astype(np.float32)


def run(mic: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lin = LinearEchoEstimator()
    out, ratio, trusted = [], [], []
    for k in range(len(mic) // FRAME):
        s = slice(k * FRAME, (k + 1) * FRAME)
        out.append(lin.process(mic[s], ref[s]))
        ratio.append(lin.echo_ratio_db)
        trusted.append(lin.trusted and lin.ref_active)  # far-end gaps: left to the VAD (noise only)
    return np.concatenate(out), np.array(ratio), np.array(trusted)


def longest_run(v: np.ndarray) -> int:
    best = cur = 0
    for x in v:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def scene(user_db: float | None, gain: float = 2.0, delay_ms: float = 40.0, secs: float = 10.0):
    ref = talker(secs, 1, 120.0)
    echo = echo_of(ref, gain, delay_ms)
    noise = 0.002 * np.random.default_rng(3).standard_normal(len(ref)).astype(np.float32)
    user = np.zeros_like(ref)
    if user_db is not None:  # near-end talker from 4.0 to 6.0 s, user_db relative to the echo
        u = talker(2.0, 11, 210.0)
        i0 = 4 * SR
        e_rms = float(np.sqrt(np.mean(echo[i0 : i0 + len(u)] ** 2)))
        user[i0 : i0 + len(u)] = u * (10 ** (user_db / 20)) * e_rms / float(np.sqrt(np.mean(u ** 2)))
    return ref, echo + noise + user, user


def test_quiet_near_end_over_strong_coherent_echo_is_detected():
    ref, mic, user = scene(-10.0, gain=2.0)  # user 10 dB under a loud echo
    out, ratio, trusted = run(mic, ref)
    _, ratio_e, trusted_e = run(scene(None, gain=2.0)[1], ref)  # the same echo, no user
    t = np.arange(len(ratio)) / 100
    win = (t >= 4.05) & (t < 6.0)
    flag = (trusted & (ratio > THR))[win].mean()
    flag_echo = (trusted_e & (ratio_e > THR))[win].mean()
    # the near-end frames stand out from the echo-only baseline in the same stretch of far-end audio
    assert flag > 0.15 and flag > 5 * flag_echo, (flag, flag_echo)
    # and the near-end estimate keeps the user's voice (what barge-in VAD/STT get after the pause)
    seg = slice(int(4.2 * SR), int(5.8 * SR))
    c = np.corrcoef(out[seg], user[seg])[0, 1]
    assert c > 0.9, c
    c_mic = np.corrcoef(mic[seg], user[seg])[0, 1]
    assert c_mic < 0.5, c_mic  # (the raw mic is dominated by the echo)


def test_pure_echo_is_not_near_end():
    for gain in (0.5, 1.0, 2.0):
        ref, mic, _ = scene(None, gain=gain, secs=12.0)
        _, ratio, trusted = run(mic, ref)
        flag = trusted & (ratio > THR)
        # never a 300 ms run that could start a barge-in check, and rarely a single frame
        assert longest_run(flag) < 30, (gain, longest_run(flag))
        assert flag.mean() < 0.03, (gain, flag.mean())


def test_untrusted_before_adapting_and_no_far_end():
    lin = LinearEchoEstimator()
    for _ in range(50):
        lin.process(np.full(FRAME, 0.1, np.float32), np.zeros(FRAME, np.float32))
    assert not lin.trusted and not lin.ref_active


def test_per_frame_cost_is_small():
    ref, mic, _ = scene(None, secs=3.0)
    lin = LinearEchoEstimator()
    t0 = time.perf_counter()
    k = 0
    for k in range(len(mic) // FRAME):
        lin.process(mic[k * FRAME : (k + 1) * FRAME], ref[k * FRAME : (k + 1) * FRAME])
    us = (time.perf_counter() - t0) / (k + 1) * 1e6
    assert us < 3000, f"{us:.0f} us per 10 ms frame"  # typically ~0.2 ms; generous for loaded CI


def test_block_delay_tracker_follows_frame_steps() -> None:
    """FIFO reference: the echo lag steps down by one 10 ms frame every 3 s (output vs mic clock).
    With the tracker the model stays converged across the steps, pure echo stays well under THR."""
    far = talker(12.0, 7, 120.0)
    n = len(far)
    mic = np.zeros(n, np.float32)
    for k, lag_ms in enumerate((50, 40, 30, 20)):
        s, e = k * 3 * SR, (k + 1) * 3 * SR
        d = int(lag_ms * SR / 1000)
        seg = np.zeros(e - s, np.float32)
        src = far[max(0, s - d):e - d]
        seg[len(seg) - len(src):] = src
        mic[s:e] = 1.5 * seg
    mic += 1e-3 * np.random.default_rng(1).standard_normal(n).astype(np.float32)

    def leaks(track: bool) -> tuple[int, int]:
        m = LinearEchoEstimator(track_delay=track)
        hi = 0
        for i in range(0, n - FRAME, FRAME):
            m.process(mic[i:i + FRAME], far[i:i + FRAME])
            if i >= 3 * SR and m.ref_active and m.trusted and m.echo_ratio_db > THR:
                hi += 1
        return hi, m.delay_shifts

    off, _ = leaks(False)
    on, shifts = leaks(True)
    assert shifts >= 3
    assert on < off / 2
