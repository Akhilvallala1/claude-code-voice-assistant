"""Speech-to-text on VAD-segmented utterances (sherpa-onnx offline recognizers)."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class STT(Protocol):
    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> str: ...


class FakeSTT:
    """Returns queued transcripts in order (or a fixed one)."""

    def __init__(self, transcripts: list[str] | None = None, default: str = "hello") -> None:
        self.transcripts = list(transcripts or [])
        self.default = default
        self.calls: list[int] = []

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        self.calls.append(len(samples))
        return self.transcripts.pop(0) if self.transcripts else self.default


class SherpaSTT:
    def __init__(self, family: str, files: dict[str, str], provider: str = "cpu", num_threads: int = 2) -> None:
        import sherpa_onnx

        R = sherpa_onnx.OfflineRecognizer
        if family == "moonshine":
            if "preprocessor" in files:
                self._rec = R.from_moonshine(preprocessor=files["preprocessor"], encoder=files["encoder"],
                                             uncached_decoder=files["uncached_decoder"],
                                             cached_decoder=files["cached_decoder"], tokens=files["tokens"],
                                             num_threads=num_threads, provider=provider)
            else:
                self._rec = R.from_moonshine_v2(encoder=files["encoder"], decoder=files["decoder"],
                                                tokens=files["tokens"], num_threads=num_threads, provider=provider)
        elif family == "whisper":
            self._rec = R.from_whisper(encoder=files["encoder"], decoder=files["decoder"], tokens=files["tokens"],
                                       language="en", num_threads=num_threads, provider=provider)
        else:
            raise ValueError(f"unsupported STT family {family}")

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        s = self._rec.create_stream()
        s.accept_waveform(sample_rate, np.asarray(samples, dtype=np.float32))
        self._rec.decode_stream(s)
        return s.result.text.strip()


class SherpaStreamingSTT:
    """Streaming transducer (zipformer): audio is decoded while the user speaks.

    ``begin``/``feed``/``end`` are used by the session so that, at the VAD
    endpoint, only the last few frames are left to decode. ``transcribe`` is
    the one-shot fallback (and what the benchmark compares).
    """

    streaming = True
    tail_pad_s = 1.5

    def __init__(self, files: dict[str, str], provider: str = "cpu", num_threads: int = 2) -> None:
        import sherpa_onnx

        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=files["tokens"], encoder=files["encoder"], decoder=files["decoder"], joiner=files["joiner"],
            num_threads=num_threads, sample_rate=16000, feature_dim=80, decoding_method="greedy_search",
            enable_endpoint_detection=False, provider=provider)
        self._s = None

    def _drain(self, s) -> None:
        while self._rec.is_ready(s):
            self._rec.decode_stream(s)

    def begin(self) -> None:
        self._s = self._rec.create_stream()

    def feed(self, samples: np.ndarray, sample_rate: int = 16000) -> None:
        if self._s is None:
            self.begin()
        self._s.accept_waveform(sample_rate, np.asarray(samples, dtype=np.float32))
        self._drain(self._s)

    def end(self, sample_rate: int = 16000) -> str:
        s, self._s = self._s, None
        if s is None:
            return ""
        # Tail padding flushes the encoder's chunk and right context. The Kroko model drops the
        # last word unless about 1.2 s of audio follows the speech (measured; the padding costs
        # about 30 ms of compute, not wall-clock waiting), so pad generously.
        s.accept_waveform(sample_rate, np.zeros(int(self.tail_pad_s * sample_rate), np.float32))
        s.input_finished()
        self._drain(s)
        text = self._rec.get_result(s).strip()
        return text.lower() if text.isupper() else text  # some zipformers emit ALL CAPS

    def cancel(self) -> None:
        self._s = None

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        self.begin()
        self.feed(samples, sample_rate)
        return self.end(sample_rate)
