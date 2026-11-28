"""Audio I/O backends: sounddevice (real), file/wav (headless tests), null.

All backends deliver microphone audio as 16 kHz mono float32 frames of 160
samples (10 ms) through ``on_mic_frame`` (called from a backend thread), and
play TTS audio from a :class:`PlaybackBuffer`. Every block that is actually
written to the output (device or file) is resampled to 16 kHz and pushed into
the AEC :class:`~claude_code_voice_assistant.audio.aec.ReferenceBuffer`, so the
echo canceller sees exactly what was played.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from .aec import FRAME, SR, ReferenceBuffer
from .wavio import StreamResampler, read_wav, resample, write_wav

MicCallback = Callable[[np.ndarray], None]


class PlaybackBuffer:
    """Thread-safe FIFO of output samples at the output sample rate."""

    def __init__(self, sample_rate: int, reference: ReferenceBuffer | None = None) -> None:
        self.sample_rate = sample_rate
        self.reference = reference
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._queued = 0
        self._playing = False
        self._ref_rs = StreamResampler(sample_rate, SR)
        self.on_start: Callable[[], None] | None = None  # first real sample of a burst written
        self.on_idle: Callable[[], None] | None = None  # queue ran dry after playing
        self.samples_played = 0

    def write(self, samples: np.ndarray) -> None:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(x) == 0:
            return
        with self._lock:
            self._chunks.append(x)
            self._queued += len(x)

    def clear(self) -> None:
        """Drop everything queued (barge-in). Takes effect on the next block."""
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._queued = 0
            was = self._playing
            self._playing = False
        if self.reference is not None:
            self.reference.clear()
        if was and self.on_idle:
            self.on_idle()

    @property
    def queued_samples(self) -> int:
        with self._lock:
            return self._queued

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing or self._queued > 0

    def read(self, n: int) -> np.ndarray:
        """Return exactly ``n`` samples for the device (zero padded) and feed the AEC reference."""
        out = np.zeros(n, dtype=np.float32)
        got = 0
        fire_start = fire_idle = False
        with self._lock:
            while got < n and self._chunks:
                c = self._chunks[0]
                take = min(n - got, len(c) - self._offset)
                out[got : got + take] = c[self._offset : self._offset + take]
                got += take
                self._offset += take
                if self._offset >= len(c):
                    self._chunks.popleft()
                    self._offset = 0
            self._queued -= got
            if got and not self._playing:
                self._playing = True
                fire_start = True
            elif not got and self._playing:
                self._playing = False
                fire_idle = True
            self.samples_played += got
        if self.reference is not None:
            self.reference.push(self._ref_rs.process(out))
        if fire_start and self.on_start:
            self.on_start()
        if fire_idle and self.on_idle:
            self.on_idle()
        return out


class AudioIO(Protocol):
    playback: PlaybackBuffer

    def start(self, on_mic_frame: MicCallback) -> None: ...

    def stop(self) -> None: ...

    @property
    def latency_ms(self) -> float: ...

    @property
    def mic_finished(self) -> bool: ...


class _PacedOutput:
    """Consumes a PlaybackBuffer in 10 ms blocks on a thread, optionally recording to a list."""

    def __init__(self, playback: PlaybackBuffer, realtime: bool, record: bool) -> None:
        self.playback = playback
        self.realtime = realtime
        self.record = record
        self.recorded: list[np.ndarray] = []
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def start(self) -> None:
        self._t = threading.Thread(target=self._run, name="ccva-out", daemon=True)
        self._t.start()

    def _run(self) -> None:
        n = self.playback.sample_rate // 100
        nxt = time.monotonic()
        while not self._stop.is_set():
            block = self.playback.read(n)
            if self.record and np.any(block):
                self.recorded.append(block)
            if self.realtime:
                nxt += 0.01
                d = nxt - time.monotonic()
                if d > 0:
                    time.sleep(d)
                else:
                    nxt = time.monotonic()
            else:
                time.sleep(0.0005)

    def stop(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(timeout=2)


class NullAudioIO:
    """No microphone. Playback is paced in real time and optionally written to a wav."""

    def __init__(self, out_sample_rate: int, out_wav: str | Path | None = None,
                 reference: ReferenceBuffer | None = None, realtime: bool = True) -> None:
        self.playback = PlaybackBuffer(out_sample_rate, reference)
        self.out_wav = Path(out_wav) if out_wav else None
        self._out = _PacedOutput(self.playback, realtime, record=self.out_wav is not None)

    def start(self, on_mic_frame: MicCallback) -> None:
        self._out.start()

    def stop(self) -> None:
        self._out.stop()
        if self.out_wav is not None:
            data = np.concatenate(self._out.recorded) if self._out.recorded else np.zeros(0, np.float32)
            write_wav(self.out_wav, data, self.playback.sample_rate)

    @property
    def latency_ms(self) -> float:
        return 0.0

    @property
    def mic_finished(self) -> bool:
        return True


class FileAudioIO(NullAudioIO):
    """Feeds a wav file as the microphone (resampled to 16 kHz), then trailing silence."""

    def __init__(self, wav: str | Path, out_sample_rate: int, out_wav: str | Path | None = None,
                 reference: ReferenceBuffer | None = None, realtime: bool = True,
                 trailing_silence_s: float = 60.0) -> None:
        super().__init__(out_sample_rate, out_wav, reference, realtime)
        x, sr = read_wav(wav)
        self.mic = resample(x, sr, SR)
        self.realtime = realtime
        self.trailing_silence_s = trailing_silence_s
        self._stop = threading.Event()
        self._mic_done = threading.Event()
        self._t: threading.Thread | None = None

    def start(self, on_mic_frame: MicCallback) -> None:
        super().start(on_mic_frame)
        self._t = threading.Thread(target=self._run, args=(on_mic_frame,), name="ccva-mic", daemon=True)
        self._t.start()

    def _run(self, cb: MicCallback) -> None:
        n = len(self.mic) // FRAME
        silent = np.zeros(FRAME, dtype=np.float32)
        total = n + int(self.trailing_silence_s * 100)
        nxt = time.monotonic()
        for i in range(total):
            if self._stop.is_set():
                break
            if i == n:
                self._mic_done.set()
            cb(self.mic[i * FRAME : (i + 1) * FRAME] if i < n else silent)
            if self.realtime:
                nxt += 0.01
                d = nxt - time.monotonic()
                if d > 0:
                    time.sleep(d)
        self._mic_done.set()

    def stop(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(timeout=2)
        super().stop()

    @property
    def mic_finished(self) -> bool:
        return self._mic_done.is_set()


class SoundDeviceAudioIO:
    """Real microphone + speakers via sounddevice (PortAudio)."""

    def __init__(self, out_sample_rate: int, reference: ReferenceBuffer | None = None,
                 input_device: str | int | None = None, output_device: str | int | None = None) -> None:
        import sounddevice as sd

        self._sd = sd
        self.playback = PlaybackBuffer(out_sample_rate, reference)
        self.input_device = _dev(input_device)
        self.output_device = _dev(output_device)
        self._in = None
        self._out = None
        self.status_errors = 0

    def start(self, on_mic_frame: MicCallback) -> None:
        sd = self._sd

        def in_cb(indata, frames, t, status):
            if status:
                self.status_errors += 1
            on_mic_frame(indata[:, 0].copy())

        def out_cb(outdata, frames, t, status):
            if status:
                self.status_errors += 1
            outdata[:, 0] = self.playback.read(frames)

        self._out = sd.OutputStream(samplerate=self.playback.sample_rate, channels=1, dtype="float32",
                                    blocksize=self.playback.sample_rate // 100, device=self.output_device,
                                    callback=out_cb, latency="low")
        self._in = sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=FRAME,
                                  device=self.input_device, callback=in_cb, latency="low")
        self._out.start()
        self._in.start()

    def stop(self) -> None:
        for s in (self._in, self._out):
            if s is not None:
                try:
                    s.stop()
                    s.close()
                except Exception:
                    pass

    @property
    def latency_ms(self) -> float:
        tot = 0.0
        for s in (self._in, self._out):
            if s is not None:
                tot += float(s.latency) * 1000.0
        return tot

    @property
    def mic_finished(self) -> bool:
        return False


def _dev(d: str | int | None):
    if d is None or d == "":
        return None
    try:
        return int(d)
    except (TypeError, ValueError):
        return d


def list_devices() -> str:
    import sounddevice as sd

    return str(sd.query_devices())
