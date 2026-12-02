"""Voice activity detection: per-frame speech decisions.

The turn state machine consumes one boolean per 10 ms frame. The real backend
is sherpa-onnx Silero VAD (or TEN VAD); its window is 512 samples (32 ms) for
Silero / 256 for TEN, so frames are buffered and the latest decision is held.
Endpointing (trailing silence) is done by the state machine, not here, so the
sherpa VAD is configured with very short min speech/silence durations.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class VAD(Protocol):
    def is_speech(self, frame: np.ndarray) -> bool: ...

    def reset(self) -> None: ...


class EnergyVAD:
    """Simple RMS threshold VAD. Used as FakeVAD in tests and for --fake runs."""

    def __init__(self, threshold: float = 0.02) -> None:
        self.threshold = threshold

    def is_speech(self, frame: np.ndarray) -> bool:
        f = np.asarray(frame, dtype=np.float32)
        return bool(len(f)) and float(np.sqrt(np.mean(f * f))) >= self.threshold

    def reset(self) -> None:
        pass

    def clone(self) -> EnergyVAD:
        """An independent instance with the same settings (R3-04 near-end VAD)."""
        return EnergyVAD(self.threshold)


FakeVAD = EnergyVAD


class ScriptedVAD:
    """Returns a predetermined sequence of decisions (tests)."""

    def __init__(self, decisions: list[bool]) -> None:
        self.decisions = list(decisions)
        self.i = 0

    def is_speech(self, frame: np.ndarray) -> bool:
        d = self.decisions[self.i] if self.i < len(self.decisions) else False
        self.i += 1
        return d

    def reset(self) -> None:
        self.i = 0


class SherpaVAD:
    def __init__(self, model_path: str, family: str = "silero", threshold: float = 0.5,
                 provider: str = "cpu", num_threads: int = 1, sample_rate: int = 16000) -> None:
        import sherpa_onnx

        self._args = (model_path, family, threshold, provider, num_threads, sample_rate)
        cfg = sherpa_onnx.VadModelConfig()
        if family == "ten":
            cfg.ten_vad.model = model_path
            cfg.ten_vad.threshold = threshold
            cfg.ten_vad.min_silence_duration = 0.05
            cfg.ten_vad.min_speech_duration = 0.05
            self.window = cfg.ten_vad.window_size or 256
        else:
            cfg.silero_vad.model = model_path
            cfg.silero_vad.threshold = threshold
            cfg.silero_vad.min_silence_duration = 0.05
            cfg.silero_vad.min_speech_duration = 0.05
            self.window = cfg.silero_vad.window_size or 512
        cfg.sample_rate = sample_rate
        cfg.num_threads = num_threads
        cfg.provider = provider
        self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)
        self._buf = np.zeros(0, dtype=np.float32)
        self._last = False

    def is_speech(self, frame: np.ndarray) -> bool:
        self._buf = np.concatenate([self._buf, np.asarray(frame, dtype=np.float32)])
        while len(self._buf) >= self.window:
            w, self._buf = self._buf[: self.window], self._buf[self.window :]
            self._vad.accept_waveform(w)
            self._last = bool(self._vad.is_speech_detected())
            while not self._vad.empty():  # we only need decisions, drop segments
                self._vad.pop()
        return self._last

    def reset(self) -> None:
        self._vad.reset()
        self._buf = np.zeros(0, dtype=np.float32)
        self._last = False

    def clone(self) -> SherpaVAD:
        """An independent instance (own model state) with the same settings (R3-04 near-end VAD)."""
        return SherpaVAD(*self._args)
