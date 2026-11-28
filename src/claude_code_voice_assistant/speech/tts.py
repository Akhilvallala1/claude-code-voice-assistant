"""Text-to-speech (sherpa-onnx OfflineTts: Piper/VITS or Kokoro) with streaming chunks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

# on_chunk(samples) -> bool keep_going
ChunkCallback = Callable[[np.ndarray], bool]


class TTS(Protocol):
    sample_rate: int

    def synthesize(self, text: str, on_chunk: ChunkCallback) -> None:
        """Synthesize ``text``, delivering audio as it is produced. Stop early if on_chunk returns False."""


class FakeTTS:
    """Deterministic tone per sentence: 40 ms of audio per word, in 2 chunks."""

    def __init__(self, sample_rate: int = 16000, amplitude: float = 0.2) -> None:
        self.sample_rate = sample_rate
        self.amplitude = amplitude
        self.spoken: list[str] = []

    def synthesize(self, text: str, on_chunk: ChunkCallback) -> None:
        self.spoken.append(text)
        n = max(1, len(text.split())) * int(0.04 * self.sample_rate)
        t = np.arange(n) / self.sample_rate
        x = (self.amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        half = n // 2
        if on_chunk(x[:half]):
            on_chunk(x[half:])


class SherpaTTS:
    def __init__(self, family: str, files: dict[str, str], provider: str = "cpu", num_threads: int = 2,
                 speed: float = 1.0, sid: int = 0) -> None:
        import sherpa_onnx

        problem = tts_version_problem(getattr(sherpa_onnx, "__version__", ""))
        if problem:
            raise RuntimeError(problem)
        mc = sherpa_onnx.OfflineTtsModelConfig()
        if family == "piper":
            mc.vits = sherpa_onnx.OfflineTtsVitsModelConfig(model=files["model"], tokens=files["tokens"],
                                                            data_dir=files["data_dir"])
        elif family == "kokoro":
            mc.kokoro = sherpa_onnx.OfflineTtsKokoroModelConfig(model=files["model"], voices=files["voices"],
                                                                tokens=files["tokens"], data_dir=files["data_dir"])
        else:
            raise ValueError(f"unsupported TTS family {family}")
        mc.num_threads = num_threads
        mc.provider = provider
        cfg = sherpa_onnx.OfflineTtsConfig(model=mc, max_num_sentences=1)
        self._tts = sherpa_onnx.OfflineTts(cfg)
        self.sample_rate = int(self._tts.sample_rate)
        self.speed = speed
        self.sid = sid

    def synthesize(self, text: str, on_chunk: ChunkCallback) -> None:
        def cb(samples, progress) -> int:
            return 1 if on_chunk(np.array(samples, dtype=np.float32)) else 0

        delivered = [False]

        def cb2(samples, progress) -> int:
            delivered[0] = True
            return cb(samples, progress)

        audio = self._tts.generate(text, sid=self.sid, speed=self.speed, callback=cb2)
        if not delivered[0]:
            samples = getattr(audio, "samples", None)
            if samples is not None and len(samples):
                on_chunk(np.array(samples, dtype=np.float32))  # callback unsupported: deliver whole
            elif any(c.isalnum() for c in text):
                raise RuntimeError(f"TTS produced no audio for {text[:40]!r} ({tts_version_problem() or 'unknown cause'})")


def tts_version_problem(version: str | None = None) -> str | None:
    """sherpa-onnx 2.x dropped espeak-ng, so Piper/Kokoro text input yields silence."""
    if version is None:
        try:
            import sherpa_onnx

            version = getattr(sherpa_onnx, "__version__", "")
        except Exception:
            return None
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        return None
    if major >= 2:
        return (f"sherpa-onnx {version} has no espeak-ng text frontend; Piper/Kokoro need sherpa-onnx<2 "
                "(pip install 'sherpa-onnx<2')")
    return None
