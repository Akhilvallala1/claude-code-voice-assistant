"""Shared helpers for the headless capture bench and the simulated session.

Synthesizes "user" speech with the local TTS voices, then makes it look like a
real laptop microphone: 48 kHz, stereo with slightly different channels, a
moderate (often quiet) level and light background noise. Nothing is written
into the repo.
"""

from __future__ import annotations

import numpy as np

from claude_code_voice_assistant.audio.wavio import resample
from claude_code_voice_assistant.models import ModelManager, find_files

MIC_SR = 48000


def load_tts(mm: ModelManager, mid: str, sid: int = 0, threads: int = 2):
    from claude_code_voice_assistant.speech.tts import SherpaTTS

    spec = mm.spec(mid)
    return SherpaTTS(spec.family, find_files(spec.family, mm.ensure(mid, quiet=True)), num_threads=threads, sid=sid)


def synth48(tts, text: str) -> np.ndarray:
    parts: list[np.ndarray] = []
    tts.synthesize(text, lambda c: parts.append(np.asarray(c, np.float32)) or True)
    x = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    return resample(x, tts.sample_rate, MIC_SR).astype(np.float32)


def trim(x: np.ndarray, rel: float = 0.01, keep_s: float = 0.03) -> np.ndarray:
    """Remove the TTS voice's own leading/trailing silence so pauses are exactly what we ask for."""
    if not len(x):
        return x
    idx = np.nonzero(np.abs(x) > rel * float(np.max(np.abs(x))))[0]
    k = int(keep_s * MIC_SR)
    return x[max(0, idx[0] - k): idx[-1] + k]


def speech_with_pauses(tts, pieces: list[str], pause_s: float) -> np.ndarray:
    """Phrase pieces separated by natural pauses ("Is a project available ... list the files").

    ``pause_s`` is the real silence between the words (the voice's own padding is trimmed)."""
    gap = np.zeros(int(pause_s * MIC_SR), np.float32)
    out: list[np.ndarray] = []
    for i, p in enumerate(pieces):
        if i:
            out.append(gap)
        out.append(trim(synth48(tts, p)))
    return np.concatenate(out)


def set_peak(x: np.ndarray, peak: float) -> np.ndarray:
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x * (peak / m)).astype(np.float32) if m > 0 else x


def room_noise(n: int, rms: float, seed: int = 0) -> np.ndarray:
    """Light background noise: brown-ish hum plus a little hiss (fan / room tone)."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1 / MIC_SR)
    spec *= np.where(f > 40, 1 / np.sqrt(np.maximum(f, 1.0)), 0.0)  # pink-ish room tone
    pink = np.fft.irfft(spec, n).astype(np.float32)
    t = np.arange(n) / MIC_SR
    hum = 0.3 * np.sin(2 * np.pi * 120 * t)
    x = pink / (np.std(pink) + 1e-9) + 0.3 * white + hum
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * rms).astype(np.float32)


def to_stereo_mic(mono48: np.ndarray, noise_rms: float = 0.002, seed: int = 0) -> np.ndarray:
    """(n, 2) float32 at 48 kHz: channels differ slightly (delay + gain), with independent noise."""
    n = len(mono48)
    right = np.concatenate([np.zeros(3, np.float32), mono48[:-3]]) * 0.9 if n > 3 else mono48
    left = mono48 + room_noise(n, noise_rms, seed)
    right = right + room_noise(n, noise_rms, seed + 1)
    return np.stack([left, right], axis=1).astype(np.float32)


def silence48(s: float) -> np.ndarray:
    return np.zeros(int(s * MIC_SR), np.float32)
