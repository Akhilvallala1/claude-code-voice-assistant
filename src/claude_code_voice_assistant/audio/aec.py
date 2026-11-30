"""Acoustic echo cancellation fed with the exact playback reference.

Backend: the WebRTC AudioProcessingModule (AEC3) bundled in the ``livekit``
wheel (``livekit.rtc.AudioProcessingModule``), which ships prebuilt binaries for
Linux, macOS and Windows. See docs/DECISIONS.md for the evaluation.

Data flow::

    output callback --(exact samples written, resampled to 16 kHz)--> ReferenceBuffer
    mic frame (10 ms) + one reference frame (10 ms) --> EchoCanceller.process --> cleaned frame

The ``ReferenceBuffer`` keeps the far-end signal in 10 ms frames. An optional
``offset_ms`` delays the reference (adds leading silence) to compensate for a
known device latency when the AEC's internal delay estimator needs help; the
measured output+input latency is also passed to ``set_stream_delay_ms``.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Protocol

import numpy as np

SR = 16000
FRAME = 160  # 10 ms at 16 kHz


class ReferenceBuffer:
    """Thread-safe queue of 16 kHz far-end samples, popped in 10 ms frames.

    Two alignment modes:

    * FIFO (default): one reference frame per mic frame, in order. ``clear()`` (barge-in)
      replaces the queued audio with silence instead of emptying it, so the
      reference-to-mic offset does not jump.
    * Time based: when ``push`` gets the DAC time of its first sample and ``pop_frame``
      gets the ADC time of the mic frame (same clock, e.g. PortAudio stream time), the
      frame whose DAC time is closest to the ADC time is returned and older frames are
      discarded (``skipped``). Frames due in the future are kept and silence is returned.
    """

    def __init__(self, offset_ms: float = 0.0, max_seconds: float = 2.0) -> None:
        self._lock = threading.Lock()
        self._q: deque[np.ndarray] = deque()
        self._ts: deque[float | None] = deque()
        self._partial = np.zeros(0, dtype=np.float32)
        self._partial_t: float | None = None
        self._max_frames = max(1, int(max_seconds * SR / FRAME))
        self.offset_ms = offset_ms
        self.dropped = 0  # frames dropped because the buffer was full
        self.skipped = 0  # frames discarded by time alignment (too old)
        self.starved = 0  # pops that found no frame due
        self._primed = False

    def _prime(self) -> None:
        n = int(round(self.offset_ms * SR / 1000.0))
        if n > 0:
            self._push_locked(np.zeros(n, dtype=np.float32), None)
        self._primed = True

    def push(self, samples16k: np.ndarray, t_dac: float | None = None) -> None:
        """Append far-end samples; ``t_dac`` is when their first sample reaches the speaker."""
        with self._lock:
            if not self._primed:
                self._prime()
            self._push_locked(np.asarray(samples16k, dtype=np.float32).reshape(-1), t_dac)

    def _push_locked(self, x: np.ndarray, t_dac: float | None) -> None:
        npart = len(self._partial)
        t0 = (self._partial_t if npart else None) if t_dac is None else t_dac - npart / SR
        buf = np.concatenate([self._partial, x]) if npart else x
        n = len(buf) // FRAME
        for i in range(n):
            self._q.append(buf[i * FRAME : (i + 1) * FRAME].copy())
            self._ts.append(None if t0 is None else t0 + i * FRAME / SR)
        self._partial = buf[n * FRAME :].copy()
        self._partial_t = None if t0 is None else t0 + n * FRAME / SR
        while len(self._q) > self._max_frames:
            self._q.popleft()
            self._ts.popleft()
            self.dropped += 1

    def pop_frame(self, t_adc: float | None = None) -> np.ndarray:
        """Reference frame for a mic frame (captured at ``t_adc`` if known), or silence."""
        with self._lock:
            if t_adc is not None and self._ts and self._ts[0] is not None:
                q, ts = self._q, self._ts
                while len(q) > 1:
                    a, b = ts[0], ts[1]
                    if a is None or b is None or abs(b - t_adc) > abs(a - t_adc):
                        break
                    q.popleft()
                    ts.popleft()
                    self.skipped += 1
                t0 = ts[0]
                if t0 is not None and t0 - t_adc > FRAME / SR / 2:  # nothing due yet
                    self.starved += 1
                    return np.zeros(FRAME, dtype=np.float32)
                ts.popleft()
                return q.popleft()
            if self._q:
                self._ts.popleft()
                return self._q.popleft()
            self.starved += 1
        return np.zeros(FRAME, dtype=np.float32)

    def clear(self) -> None:
        """Silence everything queued (barge-in) while keeping the alignment (length and timestamps)."""
        with self._lock:
            for i in range(len(self._q)):
                self._q[i] = np.zeros(FRAME, dtype=np.float32)
            self._partial = np.zeros(len(self._partial), dtype=np.float32)

    @property
    def has_timestamps(self) -> bool:
        with self._lock:
            return bool(self._ts) and self._ts[-1] is not None

    def __len__(self) -> int:
        with self._lock:
            return len(self._q)


class EchoCanceller(Protocol):
    available: bool

    def process(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray: ...

    def set_delay_ms(self, ms: int) -> None: ...


class NullEchoCanceller:
    """Pass-through (headphones mode, or AEC library unavailable)."""

    available = False

    def process(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return mic

    def set_delay_ms(self, ms: int) -> None:
        pass


def _to_i16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


class WebRtcEchoCanceller:
    """WebRTC AEC3 via livekit.rtc.AudioProcessingModule (10 ms, 16 kHz, mono)."""

    available = True

    def __init__(self, noise_suppression: bool = False, high_pass: bool = True, delay_ms: int = 0) -> None:
        from livekit import rtc  # imported lazily: optional at runtime

        self._rtc = rtc
        self._apm = rtc.AudioProcessingModule(
            echo_cancellation=True, noise_suppression=noise_suppression, high_pass_filter=high_pass,
            auto_gain_control=False,
        )
        self.set_delay_ms(delay_ms)

    def set_delay_ms(self, ms: int) -> None:
        self._apm.set_stream_delay_ms(int(max(0, ms)))

    def process(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        rtc = self._rtc
        r = _to_i16(ref)
        m = _to_i16(mic)
        rf = rtc.AudioFrame(r.tobytes(), SR, 1, FRAME)
        self._apm.process_reverse_stream(rf)
        mf = rtc.AudioFrame(m.tobytes(), SR, 1, FRAME)
        self._apm.process_stream(mf)
        out = np.frombuffer(bytes(mf.data), dtype=np.int16)
        return out.astype(np.float32) / 32768.0


def aec_backend_available() -> tuple[bool, str]:
    try:
        from livekit import rtc

        rtc.AudioProcessingModule(echo_cancellation=True)
        return True, "livekit.rtc.AudioProcessingModule (WebRTC AEC3)"
    except Exception as e:  # ImportError or native load failure
        return False, f"unavailable ({type(e).__name__}: {e})"


def make_echo_canceller(enabled: bool, delay_ms: int = 0, warn=print) -> EchoCanceller:
    if not enabled:
        return NullEchoCanceller()
    try:
        return WebRtcEchoCanceller(delay_ms=delay_ms)
    except Exception as e:
        warn(f"warning: echo cancellation unavailable ({type(e).__name__}: {e}); continuing without AEC. "
             "Barge-in will only work reliably with headphones (--headphones).")
        return NullEchoCanceller()
