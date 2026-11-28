"""Conservative level normalization of a captured utterance before STT."""

from __future__ import annotations

import numpy as np


def normalize_gain(x: np.ndarray, target_rms: float = 0.08, max_gain_db: float = 12.0,
                   noise_floor_rms: float = 0.004, peak_limit: float = 0.9, frame: int = 160) -> np.ndarray:
    """Bring a quiet utterance up to a moderate level; never attenuate, never clip.

    The level is measured on the louder half of 10 ms frames (the speech, not the
    pre-roll silence). Clips whose speech level is below ``noise_floor_rms`` are
    treated as silence/noise and returned unchanged. Gain is capped at
    ``max_gain_db`` and limited so the peak stays below ``peak_limit``.
    """
    x = np.asarray(x, dtype=np.float32)
    if len(x) < frame:
        return x
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1))
    loud = np.sort(rms)[n // 2:]
    level = float(np.sqrt(np.mean(loud ** 2))) if len(loud) else 0.0
    if level < noise_floor_rms or level >= target_rms:
        return x
    gain = min(target_rms / level, 10 ** (max_gain_db / 20.0))
    peak = float(np.max(np.abs(x)))
    if peak > 0:
        gain = min(gain, peak_limit / peak)
    if gain <= 1.0:
        return x
    return (x * gain).astype(np.float32)
