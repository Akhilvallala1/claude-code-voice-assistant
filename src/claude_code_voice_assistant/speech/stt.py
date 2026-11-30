"""Speech-to-text on VAD-segmented utterances (sherpa-onnx offline recognizers)."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class STT(Protocol):
    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> str: ...


class StreamingSTT(STT, Protocol):
    """An STT that also decodes incrementally while the user speaks (e.g. SherpaStreamingSTT)."""

    streaming: bool

    def begin(self) -> None: ...

    def feed(self, samples: np.ndarray, sample_rate: int = 16000) -> None: ...

    def end(self, sample_rate: int = 16000) -> str: ...

    def cancel(self) -> None: ...


class FakeSTT:
    """Returns queued transcripts in order (or a fixed one)."""

    def __init__(self, transcripts: list[str] | None = None, default: str = "list the files please") -> None:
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
        assert self._s is not None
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


def _norm_word(w: str) -> str:
    return "".join(c for c in w.lower() if c.isalnum())


def _collapse_loops(text: str, min_repeats: int = 3, max_n: int = 10) -> str:
    """Collapse decoder loops (an n-gram repeated ``min_repeats``+ times in a row) to one copy.

    Moonshine sometimes loops on a piece that ends mid-word.
    """
    w = text.split()
    for n in range(1, max_n + 1):
        i = 0
        while i + n * min_repeats <= len(w):
            key = [_norm_word(x) for x in w[i:i + n]]
            r = 1
            while w[i + r * n:i + (r + 1) * n] and [_norm_word(x) for x in w[i + r * n:i + (r + 1) * n]] == key:
                r += 1
            if r >= min_repeats and any(key):
                del w[i + n:i + r * n]
            i += 1
    return " ".join(w)


def _join_seam(left: str, right: str, max_words: int = 6) -> str:
    """Join two transcripts, dropping words repeated across an overlapping seam.

    NF-10: only a run of 2+ matching words counts as overlap; a single repeated word at the
    seam ("... said no" + "no tests ...") may be a genuine repetition and is kept."""
    lw, rw = left.split(), right.split()
    if not lw:
        return right
    if not rw:
        return left
    for k in range(min(max_words, len(lw), len(rw)), 1, -1):
        a = [_norm_word(w) for w in lw[-k:]]
        if a == [_norm_word(w) for w in rw[:k]] and any(a):
            rw = rw[k:]
            break
    return " ".join(lw + rw)


class ChunkedSTT:
    """Wraps an offline STT so long utterances are transcribed in pieces of at most ``max_chunk_s``.

    Some offline models (moonshine via sherpa-onnx) return an empty string for inputs of
    about 10 s or more. Audio longer than ``max_chunk_s`` is cut at the quietest 30 ms frame
    in the last ``search_s`` seconds before each boundary; if that region holds no real pause,
    fixed windows with ``overlap_s`` overlap are used and repeated words at the seam are removed.
    """

    streaming = False

    def __init__(self, inner, max_chunk_s: float = 8.0, overlap_s: float = 0.5, search_s: float = 2.0,
                 quiet_ratio: float = 0.25) -> None:
        self.inner = inner
        self.max_chunk_s = max_chunk_s
        self.overlap_s = overlap_s
        self.search_s = search_s
        self.quiet_ratio = quiet_ratio

    def __getattr__(self, name):  # pass other attributes through to the wrapped engine
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def split_points(self, samples: np.ndarray, sample_rate: int = 16000) -> list[tuple[int, int]]:
        """``(start, end)`` sample ranges of the pieces (fixed windows overlap by ``overlap_s``)."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = len(x)
        max_n = int(self.max_chunk_s * sample_rate)
        if n <= max_n:
            return [(0, n)]
        win, hop = int(0.03 * sample_rate), int(0.01 * sample_rate)
        ov = int(self.overlap_s * sample_rate)
        search = min(int(self.search_s * sample_rate), max_n // 2)
        out: list[tuple[int, int]] = []
        start = 0
        while n - start > max_n:
            bound = start + max_n
            lo = bound - search
            seg = x[lo:bound]
            starts = np.arange(0, len(seg) - win + 1, hop)
            rms = np.array([np.sqrt(np.mean(seg[s:s + win] ** 2)) for s in starts])
            i = int(np.argmin(rms))
            ref = float(np.sqrt(np.mean(x[start:bound] ** 2))) or 1.0
            if rms[i] <= max(self.quiet_ratio * ref, 1e-4):
                cut = lo + int(starts[i]) + win // 2
                out.append((start, cut))
                start = cut
            else:
                out.append((start, bound))
                start = max(bound - ov, start + 1)
        out.append((start, n))
        return out

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        pieces = self.split_points(x, sample_rate)
        if len(pieces) == 1:
            return self.inner.transcribe(x, sample_rate)
        text = ""
        prev_end = 0
        for s, e in pieces:
            t = _collapse_loops(self.inner.transcribe(x[s:e], sample_rate).strip())
            text = _join_seam(text, t) if s < prev_end else f"{text} {t}".strip()
            prev_end = e
        return text
