"""WAV read/write and resampling helpers (numpy only)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Return mono float32 samples in [-1, 1] and the sample rate."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x.astype(np.float32), sr


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    x = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited-enough linear-phase resampling (windowed-sinc FIR on downsampling)."""
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out or len(x) == 0:
        return x.copy()
    if sr_out < sr_in:
        # low-pass before decimation
        cutoff = 0.5 * sr_out / sr_in * 0.95
        taps = 63
        n = np.arange(taps) - (taps - 1) / 2
        h = np.sinc(2 * cutoff * n) * np.hamming(taps)
        h /= h.sum()
        x = np.convolve(x, h.astype(np.float32), mode="same").astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    t = np.arange(n_out, dtype=np.float64) * (sr_in / sr_out)
    return np.interp(t, np.arange(len(x)), x).astype(np.float32)


class StreamResampler:
    """Stateful linear resampler for streaming blocks (used in the playback path)."""

    def __init__(self, sr_in: int, sr_out: int) -> None:
        self.sr_in = sr_in
        self.sr_out = sr_out
        self._pos = 0.0  # fractional read position into (prev_tail + new)
        self._tail = np.zeros(1, dtype=np.float32)

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.sr_in == self.sr_out:
            return x.copy()
        buf = np.concatenate([self._tail, x])
        step = self.sr_in / self.sr_out
        last = len(buf) - 1
        if last < 1:
            self._tail = buf
            return np.zeros(0, dtype=np.float32)
        t = np.arange(self._pos, last, step)
        out = np.interp(t, np.arange(len(buf)), buf).astype(np.float32)
        nxt = (t[-1] + step) if len(t) else self._pos
        self._pos = nxt - last
        self._tail = buf[-1:]
        return out


def frames(x: np.ndarray, frame_len: int) -> list[np.ndarray]:
    n = len(x) // frame_len
    return [x[i * frame_len : (i + 1) * frame_len] for i in range(n)]
