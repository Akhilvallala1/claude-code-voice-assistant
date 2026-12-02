"""Linear echo model for near-end (user) detection with AEC on (R3-04).

WebRTC AEC3 has a non-linear suppressor that, during double talk, also removes much of a
quiet user's voice. That is fine for the main signal but it hides a quiet barge-in from the
VAD and garbles its transcript. This module runs a small LINEAR echo model next to AEC3, fed
with the same mic and reference frames, and exposes:

* the near-end estimate ``mic - echo_estimate`` (no non-linear suppression, so a quiet user is
  kept). It is used for barge-in VAD/STT only, never as the main AEC output;
* ``echo_ratio_db``: power of the near-end estimate relative to the echo estimate over the last
  50 ms. With echo only it sits at minus the echo return loss enhancement (about -20 to -30 dB
  once converged); a talking user lifts it. It is a ratio, so absolute mic gain does not matter;
* ``coherence``: band-limited (300-3400 Hz) magnitude-squared coherence between the mic and the
  echo estimate, used as the double-talk detector that freezes adaptation;
* ``trusted``: the model has adapted on enough far-end audio to be used at all.

The filter is a partitioned-block frequency-domain adaptive filter (overlap-save, 10 ms blocks,
``taps_ms`` of echo path, fully constrained). It adapts fast (``mu_fast``) for the first
``fast_s`` seconds of far-end audio, then with ``mu``.
"""

from __future__ import annotations

from collections import deque

import numpy as np

SR = 16000
FRAME = 160


class LinearEchoEstimator:
    def __init__(self, taps_ms: float = 200.0, mu: float = 0.5, mu_fast: float = 1.0, fast_s: float = 2.0,
                 smooth: float = 0.85, dt_coherence: float = 0.75, trust_s: float = 1.0, min_step: float = 0.1,
                 track_delay: bool = True) -> None:
        n = FRAME
        self.n, self.m = n, 2 * n
        self.p = max(1, int(round(taps_ms / 10.0)))
        nb = n + 1
        self.X = np.zeros((self.p, nb), np.complex128)  # reference block spectra, newest first
        self.W = np.zeros((self.p, nb), np.complex128)
        self.prev_ref = np.zeros(n)
        self.pxx = np.zeros(nb)
        self.mu, self.mu_fast, self.fast_frames = mu, mu_fast, int(fast_s * 100)
        self.trust_frames = int(trust_s * 100)
        self.min_step = min_step
        self.smooth, self.dt_coherence = smooth, dt_coherence
        f = np.fft.rfftfreq(self.m, 1.0 / SR)
        self.band = (f >= 300.0) & (f <= 3400.0)
        self.win = np.hanning(self.m)
        self.sdd, self.syy = np.zeros(nb), np.zeros(nb)
        self.sdy = np.zeros(nb, np.complex128)
        self.prev_mic, self.prev_y = np.zeros(n), np.zeros(n)
        self._pe: deque[float] = deque(maxlen=15)
        self._py: deque[float] = deque(maxlen=15)
        self.coherence = 0.0
        self.adapted = 0  # frames adapted on far-end audio
        self.converged_frames = 0  # far-end frames with high mic/echo-estimate coherence
        self.ref_active = False
        # bulk-delay tracker: with a FIFO reference the reference-to-echo lag moves in whole frames
        # (10 ms every few seconds: output and mic clocks differ). The filter is also evaluated
        # shifted by one block either way; when a shifted copy clearly predicts the mic better for a
        # while, the filter is moved (exact for whole blocks), instead of re-learning for ~1 s.
        self.track_delay = track_delay
        self._shift_err = np.zeros(3)  # smoothed error power: shifted earlier, as is, shifted later
        self._shift_frames = 0
        self.delay_shifts = 0

    @property
    def trusted(self) -> bool:
        return self.adapted >= self.trust_frames

    @property
    def echo_ratio_db(self) -> float:
        """Near-end estimate power relative to echo estimate power (dB) over the last 150 ms."""
        pe = sum(self._pe) / max(len(self._pe), 1)
        py = sum(self._py) / max(len(self._py), 1)
        return float(10.0 * np.log10((pe + 1e-10) / (py + 1e-10)))

    def process(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """One 10 ms frame. Returns the near-end estimate (mic minus the linear echo estimate)."""
        n = self.n
        d = np.asarray(mic, np.float64).reshape(-1)
        r = np.asarray(ref, np.float64).reshape(-1)
        xf = np.fft.rfft(np.concatenate([self.prev_ref, r]))
        self.prev_ref = r
        self.X[1:] = self.X[:-1]
        self.X[0] = xf
        y = np.fft.irfft(np.einsum("pk,pk->k", self.W, self.X), self.m)[n:]
        e = d - y
        if self.track_delay:
            self._track_delay(d, e)
        self.ref_active = float(np.dot(r, r)) / n > 1e-7
        self._pe.append(float(np.dot(e, e)) / n)
        self._py.append(float(np.dot(y, y)) / n)
        # double-talk detector: coherence between the mic and the echo estimate (20 ms windows)
        D = np.fft.rfft(self.win * np.concatenate([self.prev_mic, d]))
        Y = np.fft.rfft(self.win * np.concatenate([self.prev_y, y]))
        self.prev_mic, self.prev_y = d, y
        a = self.smooth
        self.sdd = a * self.sdd + (1 - a) * (D.real ** 2 + D.imag ** 2)
        self.syy = a * self.syy + (1 - a) * (Y.real ** 2 + Y.imag ** 2)
        self.sdy = a * self.sdy + (1 - a) * (D * np.conj(Y))
        b = self.band
        num = float(np.sum((self.sdy[b].real ** 2 + self.sdy[b].imag ** 2) / (self.syy[b] + 1e-12)))
        self.coherence = num / (float(np.sum(self.sdd[b])) + 1e-12) if self.ref_active else 0.0
        if self.ref_active and self.coherence >= self.dt_coherence:
            self.converged_frames += 1
        # adapt on far-end audio unless the (converged) model says a near-end talker is present
        # soft double-talk control: once converged, low coherence (a talker, or an echo path change)
        # slows adaptation down but never freezes it, so drift and a moved mic are still tracked
        if self.ref_active:
            mu = self.mu_fast if self.adapted < self.fast_frames else self.mu
            if self.converged_frames >= 50:
                mu *= min(1.0, max(self.min_step, (self.coherence - 0.3) / (self.dt_coherence - 0.3)))
            self.adapted += 1
            ef = np.fft.rfft(np.concatenate([np.zeros(n), e]))
            den = np.sum(self.X.real ** 2 + self.X.imag ** 2, axis=0)
            self.pxx = np.maximum(den, 0.7 * self.pxx + 0.3 * den)  # never under-normalise an onset
            self.W += np.conj(self.X) * (mu * ef / (self.pxx + 1e-2))
            w = np.fft.irfft(self.W, self.m, axis=1)
            w[:, n:] = 0.0
            self.W = np.fft.rfft(w, axis=1)
        return e.astype(np.float32)

    def _track_delay(self, d: np.ndarray, e: np.ndarray) -> None:
        if not (self.ref_active and self.trusted):
            self._shift_frames = 0
            return
        n = self.n
        # echo now arrives one block EARLIER than the filter expects: use W[p+1] on X[p]
        y_e = np.fft.irfft(np.einsum("pk,pk->k", self.W[1:], self.X[:-1]), self.m)[n:]
        # one block LATER: W[p-1] on X[p]
        y_l = np.fft.irfft(np.einsum("pk,pk->k", self.W[:-1], self.X[1:]), self.m)[n:]
        pw = np.array([float(np.dot(r, r)) for r in (d - y_e, e, d - y_l)]) / n
        self._shift_err = pw if self._shift_frames == 0 else 0.9 * self._shift_err + 0.1 * pw
        self._shift_frames += 1
        if self._shift_frames < 20:
            return
        i = int(np.argmin(self._shift_err))
        if i != 1 and self._shift_err[i] < 0.5 * self._shift_err[1]:  # 3 dB better for ~200 ms
            if i == 0:
                self.W[:-1] = self.W[1:]
                self.W[-1] = 0.0
            else:
                self.W[1:] = self.W[:-1].copy()
                self.W[0] = 0.0
            self.delay_shifts += 1
            self._shift_frames = 0
