"""Audio I/O backends: sounddevice (real), file/wav (headless tests), null.

All backends deliver microphone audio as 16 kHz mono float32 frames of 160
samples (10 ms) through ``on_mic_frame`` (called from a backend thread), and
play TTS audio from a :class:`PlaybackBuffer`. Every block that is actually
written to the output (device or file) is resampled to 16 kHz and pushed into
the AEC :class:`~claude_code_voice_assistant.audio.aec.ReferenceBuffer`, so the
echo canceller sees exactly what was played.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .aec import FRAME, SR, ReferenceBuffer
from .wavio import StreamResampler, read_wav, resample, write_wav

MicCallback = Callable[[np.ndarray], None]

log = logging.getLogger(__name__)


def _pa_time(t, name: str) -> float | None:
    """A PortAudio callback time field, or None if the host API does not provide it (0)."""
    try:
        v = float(getattr(t, name))
    except (AttributeError, TypeError, ValueError):
        return None
    return v if v > 0 else None


class PlaybackBuffer:
    """Thread-safe FIFO of output samples at the output sample rate.

    ``generation`` guards against stale writes: a producer captures it (or the value returned
    by :meth:`bump`), passes it to :meth:`write`, and :meth:`clear` increments it under the
    same lock, so a chunk checked before a barge-in can never be queued after it.
    ``last_read_t`` (``time.monotonic()`` of the last :meth:`read`) is the output callback
    heartbeat for a playout watchdog.
    """

    def __init__(self, sample_rate: int, reference: ReferenceBuffer | None = None) -> None:
        self.sample_rate = sample_rate
        self.reference = reference
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._queued = 0
        self._playing = False
        self._paused = False
        self._ref_rs = StreamResampler(sample_rate, SR)
        self.on_start: Callable[[], None] | None = None  # first real sample of a burst written
        self.on_idle: Callable[[], None] | None = None  # queue ran dry after playing
        self.samples_played = 0
        self.generation = 0
        self.stale_writes = 0
        self.last_read_t: float | None = None
        # NF-01/NF-02: when samples actually left the buffer for the device. ``clock`` is the
        # session clock (time.monotonic by default); ``bursts`` holds [start, end] of the most
        # recent playout intervals in that clock, ``end`` = when the last played sample reaches the DAC.
        self.clock: Callable[[], float] = time.monotonic
        self.bursts: deque[list[float]] = deque(maxlen=256)
        self.last_played_time: float | None = None

    def played_near(self, t: float, tail_s: float, lead_s: float = 0.1) -> bool:
        """True if real playout overlapped ``t`` or ended less than ``tail_s`` before it."""
        with self._lock:
            return any(b[0] - lead_s <= t <= b[1] + tail_s for b in self.bursts)

    def write(self, samples: np.ndarray, gen: int | None = None) -> bool:
        """Queue samples. With ``gen``, they are dropped (returns False) if a clear happened since."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        with self._lock:
            if gen is not None and gen != self.generation:
                self.stale_writes += 1
                return False
            if len(x) == 0:
                return True
            self._chunks.append(x)
            self._queued += len(x)
        return True

    def bump(self) -> int:
        """Invalidate pending writers without clearing the queue; returns the new generation."""
        with self._lock:
            self.generation += 1
            return self.generation

    def clear(self, gen: int | None = None) -> int:
        """Drop everything queued (barge-in). Takes effect on the next block.

        Increments ``generation`` (or sets it to ``gen`` if given) and returns it.
        """
        with self._lock:
            self.generation = self.generation + 1 if gen is None else gen
            new_gen = self.generation
            self._chunks.clear()
            self._offset = 0
            self._queued = 0
            self._paused = False
            was = self._playing
            self._playing = False
        if self.reference is not None:
            self.reference.clear()
        if was and self.on_idle:
            self.on_idle()
        return new_gen

    def pause(self) -> None:
        """Output silence but keep everything queued (barge-in phase 1)."""
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def queued_samples(self) -> int:
        with self._lock:
            return self._queued

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing or self._queued > 0

    def read(self, n: int, t_dac: float | None = None, lead_s: float = 0.0) -> np.ndarray:
        """Return exactly ``n`` samples for the device (zero padded) and feed the AEC reference.

        ``t_dac`` is the time the first sample reaches the DAC (PortAudio stream clock), if known.
        ``lead_s`` is how far in the future (DAC time minus now) the block will actually play.
        """
        self.last_read_t = time.monotonic()
        now = self.clock()
        out = np.zeros(n, dtype=np.float32)
        got = 0
        fire_start = fire_idle = False
        with self._lock:
            while got < n and self._chunks and not self._paused:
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
            elif not got and self._playing and not self._paused:
                self._playing = False
                fire_idle = True
            self.samples_played += got
            if got:
                p0 = now + max(0.0, lead_s)
                p1 = p0 + got / self.sample_rate
                if fire_start or not self.bursts or p0 - self.bursts[-1][1] > 0.25:
                    self.bursts.append([p0, p1])
                else:
                    self.bursts[-1][1] = p1
                self.last_played_time = p1
        if self.reference is not None:
            y = self._ref_rs.process(out)
            # the resampler output ends where this block ends
            t0 = None if t_dac is None else t_dac + n / self.sample_rate - len(y) / SR
            if t0 is None:
                self.reference.push(y)
            else:
                self.reference.push(y, t0)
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
        self._in: Any = None
        self._out: Any = None
        self.status_errors = 0
        # ADC time (PortAudio stream clock) of the mic frame being delivered to on_mic_frame, or
        # None if the host API gives no timestamps. Read it synchronously inside the callback to
        # align the AEC reference by time: ``reference.pop_frame(io.mic_frame_adc_time)``.
        self.mic_frame_adc_time: float | None = None

    def _input_format(self) -> tuple[int, int]:
        """Native sample rate and channel count of the input device (fallback 48 kHz)."""
        sr, ch = 48000, 1
        try:
            info = self._sd.query_devices(self.input_device, "input")
            sr = int(round(float(info.get("default_samplerate") or 48000))) or 48000
            ch = max(1, min(2, int(info.get("max_input_channels") or 1)))
        except Exception as e:
            log.warning("could not query input device %r (%s: %s); assuming %d Hz, %d channel(s)",
                        self.input_device, type(e).__name__, e, sr, ch)
        return sr, ch

    def start(self, on_mic_frame: MicCallback) -> None:
        sd = self._sd
        in_sr, in_ch = self._input_format()
        self.input_sample_rate, self.input_channels = in_sr, in_ch
        conv = MicConverter(in_sr)

        def in_cb(indata, frames, t, status):
            if status:
                self.status_errors += 1
            frames_out = conv.process(indata, _pa_time(t, "inputBufferAdcTime"))
            for f, ta in zip(frames_out, conv.last_frame_times, strict=True):
                self.mic_frame_adc_time = ta
                on_mic_frame(f)

        def out_cb(outdata, frames, t, status):
            if status:
                self.status_errors += 1
            dac, cur = _pa_time(t, "outputBufferDacTime"), _pa_time(t, "currentTime")
            lead = dac - cur if dac is not None and cur is not None else 0.0
            outdata[:, 0] = self.playback.read(frames, dac, lead)

        self._out = sd.OutputStream(samplerate=self.playback.sample_rate, channels=1, dtype="float32",
                                    blocksize=self.playback.sample_rate // 100, device=self.output_device,
                                    callback=out_cb, latency="low")
        self._in = sd.InputStream(samplerate=in_sr, channels=in_ch, dtype="float32", blocksize=in_sr // 100,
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


class MicConverter:
    """Device input blocks (any rate, 1..N channels) -> 16 kHz mono 160-sample frames.

    Downmixes by averaging channels (not just channel 0), resamples with a stateful
    :class:`StreamResampler` and re-blocks into exact 10 ms frames.
    """

    def __init__(self, in_sr: int, taps: int = 63) -> None:
        self.in_sr = in_sr
        self._rs = StreamResampler(in_sr, SR)
        self._pending = np.zeros(0, dtype=np.float32)
        self.last_frame_times: list[float | None] = []  # ADC time of each frame from the last process()
        # anti-alias low-pass (windowed sinc, ~7.2 kHz) before the linear decimation
        self._fir: np.ndarray | None = None
        if in_sr > SR:
            fc = 7200.0 / in_sr
            k = np.arange(taps) - (taps - 1) / 2
            h = 2 * fc * np.sinc(2 * fc * k) * np.blackman(taps)
            self._fir = (h / h.sum()).astype(np.float32)
            self._hist = np.zeros(taps - 1, dtype=np.float32)

    def process(self, block: np.ndarray, t_adc: float | None = None) -> list[np.ndarray]:
        """Frames completed by this block. ``t_adc`` (capture time of the block's first sample)
        gives each frame's approximate capture time in ``last_frame_times`` (filter delay ignored)."""
        x = np.asarray(block, dtype=np.float32)
        n_in = x.shape[0]
        mono = (x.mean(axis=1) if x.ndim == 2 else x.reshape(-1)).astype(np.float32)
        if self._fir is not None and len(mono):
            ext = np.concatenate([self._hist, mono])
            mono = np.convolve(ext, self._fir, mode="valid").astype(np.float32)
            self._hist = ext[-(len(self._fir) - 1):]
        y = self._rs.process(mono)
        buf = np.concatenate([self._pending, y]) if len(self._pending) else y
        n = len(buf) // FRAME
        out = [buf[i * FRAME:(i + 1) * FRAME].copy() for i in range(n)]
        self._pending = buf[n * FRAME:].copy()
        if t_adc is None:
            self.last_frame_times = [None] * n
        else:
            end = t_adc + n_in / self.in_sr - len(self._pending) / SR  # end of the last frame
            self.last_frame_times = [end - (n - i) * FRAME / SR for i in range(n)]
        return out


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


# ---------------------------------------------------------------------------
# Built-in speaker detection (for --headphones on a laptop without headphones)

_BUILTIN_SPEAKER_RE = re.compile(
    r"\b(?:macbook(?:\s+(?:pro|air))?|imac|mac\s*mini|mac\s*studio|mac\s*pro)\s+speakers?\b"
    r"|\bbuilt[\s-]*in\s+(?:output|speakers?|audio\s+output)\b"
    r"|\binternal\s+speakers?\b",
    re.I,
)
_NOT_SPEAKER_RE = re.compile(r"airpods|headphone|headset|earbud|earphone|bluetooth|usb|hdmi|displayport|beats",
                             re.I)


def is_builtin_speaker(name: str | None, transport: str | None = None) -> bool:
    """True if an output device looks like the computer's own loudspeakers.

    ``transport`` is an optional transport type (CoreAudio "built-in"); a name that clearly
    names headphones/headsets/USB/HDMI is never treated as speakers.
    """
    n = (name or "").strip()
    if n and _NOT_SPEAKER_RE.search(n):
        return False
    if transport and re.sub(r"[\s_-]", "", transport.lower()) in ("builtin", "bltn"):
        return not n or "speaker" in n.lower() or "output" in n.lower()
    return bool(n and _BUILTIN_SPEAKER_RE.search(n))


def output_device_name(device: str | int | None = None) -> str | None:
    """Name of the selected (or default) output device, or None if it cannot be queried."""
    try:
        import sounddevice as sd

        info = sd.query_devices(_dev(device), "output")
        name = info.get("name") if isinstance(info, dict) else getattr(info, "name", None)
        return str(name) if name else None
    except Exception:
        return None


_HEADPHONES_RE = re.compile(r"airpods|headphone|headset|earbud|earphone|ear\s*pods|beats|\bbuds\b|"
                            r"wh-1000|wf-1000|bose\s*qc|in-ear|over-ear", re.I)


def is_headphones(name: str | None) -> bool:
    """True if an output device name looks like headphones / AirPods / a headset."""
    return bool(name and _HEADPHONES_RE.search(name))


def headphones_aec_decision(headphones: bool, force_headphones: bool, output_name: str | None,
                            warn=print) -> bool:
    """Whether to run AEC (NF-12). AEC is ON unless the output device name looks like headphones,
    or ``--force-headphones`` is given. ``--headphones`` alone does not turn it off for laptop,
    USB or Bluetooth speakers (or an unknown device): it warns and keeps AEC on."""
    if force_headphones:
        if output_name and not is_headphones(output_name):
            warn(f"warning: --force-headphones: AEC stays off although the output is '{output_name}' "
                 "(not headphones); the mic may hear Claude.")
        return False
    if is_headphones(output_name):
        return False
    if headphones:
        kind = "the laptop speakers" if is_builtin_speaker(output_name) else "speakers, not headphones"
        shown = f"'{output_name}'" if output_name else "(unknown device)"
        warn(f"warning: --headphones, but the output {shown} looks like {kind}, so the microphone may hear "
             "Claude. Keeping echo cancellation on (use --force-headphones to turn AEC off).")
    return True
