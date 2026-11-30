"""CT-02 (chunked STT), CT-09 (reference alignment), CT-18, CT-19 (speech redaction),
CT-20 (stale playback writes) and CT-25 (input format fallback, playback heartbeat)."""

from __future__ import annotations

import logging
import threading

import numpy as np
import pytest

from claude_code_voice_assistant.audio.aec import FRAME, SR, ReferenceBuffer
from claude_code_voice_assistant.audio.io import MicConverter, PlaybackBuffer
from claude_code_voice_assistant.speech.stt import ChunkedSTT, FakeSTT, _join_seam
from claude_code_voice_assistant.text.spoken import backup_speech, clean_spoken

# ---------------------------------------------------------------- CT-02


class RecordingSTT:
    def __init__(self, texts=None):
        self.lengths: list[int] = []
        self.texts = list(texts or [])
        self.tail_pad_s = 1.5

    def transcribe(self, samples, sample_rate=16000):
        self.lengths.append(len(samples))
        return self.texts.pop(0) if self.texts else f"w{len(self.lengths)}"


def _speech(seconds: float, pauses: list[float] = (), seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).uniform(-0.3, 0.3, int(seconds * SR)).astype(np.float32)
    for p in pauses:
        x[int(p * SR):int((p + 0.2) * SR)] = 0.0
    return x


def test_chunked_short_passthrough():
    inner = RecordingSTT(["hi there"])
    c = ChunkedSTT(inner, max_chunk_s=8.0)
    assert c.transcribe(_speech(7.9)) == "hi there"
    assert inner.lengths == [int(7.9 * SR)]
    assert c.streaming is False and c.tail_pad_s == 1.5  # attributes pass through


def test_chunked_splits_at_pause_within_last_2s():
    inner = RecordingSTT(["one two", "three four"])
    c = ChunkedSTT(inner, max_chunk_s=8.0)
    x = _speech(12.0, pauses=[6.9])
    assert c.transcribe(x) == "one two three four"
    assert len(inner.lengths) == 2 and sum(inner.lengths) == len(x)  # no overlap at a real pause
    assert 6.9 * SR <= inner.lengths[0] <= 7.1 * SR
    assert all(n <= 8 * SR for n in inner.lengths)


def test_chunked_falls_back_to_overlapping_windows():
    # NF-10: only 2+ word runs are treated as seam overlap (a single word may be a real repeat)
    inner = RecordingSTT(["a b c the cat", "the cat sat down", "sat down here"])
    c = ChunkedSTT(inner, max_chunk_s=8.0, overlap_s=0.5)
    x = _speech(20.0)  # no pause anywhere
    out = c.transcribe(x)
    assert inner.lengths[0] == 8 * SR and all(n <= 8 * SR for n in inner.lengths)
    assert sum(inner.lengths) == len(x) + 0.5 * SR * (len(inner.lengths) - 1)
    assert out == "a b c the cat sat down here"


@pytest.mark.parametrize("seconds", [5, 10, 12, 25, 30, 45])
def test_chunked_every_piece_is_capped(seconds):
    inner = RecordingSTT()
    ChunkedSTT(inner, max_chunk_s=8.0).transcribe(_speech(seconds, pauses=[3.3, 9.1, 15.5, 21.0]))
    assert all(0 < n <= 8 * SR for n in inner.lengths)
    assert sum(inner.lengths) >= seconds * SR


def test_join_seam():
    assert _join_seam("open the session", "The session file please") == "open the session file please"
    # NF-10: a single repeated word at the seam is a real repetition, not overlap
    assert _join_seam("and then he said no", "no tests were run") == "and then he said no no tests were run"
    assert _join_seam("", "x") == "x" and _join_seam("x", "") == "x"
    assert _join_seam("a b", "c d") == "a b c d"


def test_make_stt_wraps_offline(monkeypatch):
    import claude_code_voice_assistant.speech as sp

    monkeypatch.setattr(sp, "SherpaSTT", lambda family, files, **kw: RecordingSTT())
    assert sp.make_stt("moonshine", {}).max_chunk_s == 8.0
    assert sp.make_stt("whisper", {}).max_chunk_s == 20.0


# ---------------------------------------------------------------- CT-18


def test_fake_stt_default_passes_gate():
    from claude_code_voice_assistant.turn import gate_transcript

    t = FakeSTT().transcribe(np.zeros(160, np.float32))
    assert t == "list the files please"
    assert gate_transcript(t) is None  # a real turn ("hello" was rejected as too_short)


# ---------------------------------------------------------------- CT-19


def test_clean_spoken_paths_become_a_file():
    s = clean_spoken("I fixed src/claude_code_voice_assistant/session.py")
    assert "/" not in s and "session.py" not in s and "claudecode" not in s
    assert "a file" in s


def test_clean_spoken_bare_filename():
    s = clean_spoken("I reviewed calc.py and it looks fine.")
    assert "calc.py" not in s and "a file" in s


def test_backup_speech_drops_secrets_and_dotfiles():
    s = backup_speech("Done. Run `pytest -q` to check. The API key is in .env and the value starts with "
                      "sk-live-123.", max_sentences=3)
    assert "sk-" not in s and ".env" not in s and "live-123" not in s


def test_urls_become_a_link():
    assert clean_spoken("see https://example.com/x") == "see a link"
    assert "a link" in backup_speech("Docs: see https://example.com/x for details.")


def test_snake_case_not_mangled_but_emphasis_stripped():
    assert clean_spoken("call get_user_name now") == "call get_user_name now"
    assert clean_spoken("this is _really_ __bold__ and **done**") == "this is really bold and done"


def test_long_tokens_dropped():
    s = clean_spoken("commit 0123456789abcdef0123456789abcdef and token aGVsbG8gd29ybGQgdGhpcyBpcyBi1Q== ok")
    assert "0123456789" not in s and "aGVsbG8" not in s and s.endswith("ok")
    assert clean_spoken("Supercalifragilisticexpialidocious works") == "Supercalifragilisticexpialidocious works"


# ---------------------------------------------------------------- CT-20


def test_playback_write_drops_stale_generation_interleaved():
    """TTS thread checks gen, loop thread clears, then the TTS thread writes: the chunk is dropped."""
    pb = PlaybackBuffer(16000)
    checked = threading.Event()
    cleared = threading.Event()
    result = {}

    def tts_worker():
        gen = pb.generation  # the "check"
        checked.set()
        cleared.wait(2)
        result["ok"] = pb.write(np.ones(800, np.float32), gen)  # the late write

    t = threading.Thread(target=tts_worker)
    t.start()
    checked.wait(2)
    new = pb.clear()  # barge-in on the loop thread
    cleared.set()
    t.join(2)
    assert result["ok"] is False and pb.queued_samples == 0 and pb.stale_writes == 1
    assert pb.write(np.ones(10, np.float32), new) and pb.queued_samples == 10
    assert pb.write(np.ones(10, np.float32)) and pb.queued_samples == 20  # no gen: always accepted
    g = pb.bump()
    assert not pb.write(np.ones(10, np.float32), new) and pb.write(np.ones(1, np.float32), g)
    assert pb.clear(gen=42) == 42 and pb.generation == 42


# ---------------------------------------------------------------- CT-25


def test_playback_heartbeat():
    pb = PlaybackBuffer(16000)
    assert pb.last_read_t is None
    pb.read(160)
    assert pb.last_read_t is not None


def test_input_format_fallback_is_logged(caplog):
    from claude_code_voice_assistant.audio.io import SoundDeviceAudioIO

    io = SoundDeviceAudioIO.__new__(SoundDeviceAudioIO)
    io.input_device = "nope"

    class SD:
        @staticmethod
        def query_devices(*a):
            raise RuntimeError("no device")

    io._sd = SD()
    with caplog.at_level(logging.WARNING):
        assert io._input_format() == (48000, 1)
    assert "no device" in caplog.text


# ---------------------------------------------------------------- CT-09


def _ref_frame(idx: int) -> np.ndarray:
    return np.full(FRAME, float(idx + 1) / 10000.0, np.float32)


def _idx(frame: np.ndarray) -> int | None:
    return int(round(float(frame[0]) * 10000.0)) - 1 if frame.any() else None


def _simulate(timed: bool, seconds: float = 20.0, seed: int = 3):
    """Output callback pushes 10 ms reference blocks (DAC clock 100 ppm fast, callback jitter
    ±5 ms); mic frames are popped with ±5 ms processing jitter. A barge-in clear happens mid-stream.
    Returns the list of (mic index, reference index) for non-silent references."""
    rng = np.random.default_rng(seed)
    rb = ReferenceBuffer(max_seconds=2.0)
    n = int(seconds * 100)
    drift = 1.0 + 100e-6
    events = []
    for j in range(n):
        t_dac = 0.05 + j * 0.01 * drift  # speaker time of ref frame j
        events.append((t_dac - 0.03 + rng.uniform(-0.005, 0.005), 0, j, t_dac))
    for k in range(n):
        t_adc = k * 0.01
        events.append((t_adc + 0.02 + rng.uniform(-0.005, 0.005), 1, k, t_adc))
    events.append((seconds / 2, 2, 0, 0.0))
    events.sort()
    pairs = []
    for _, kind, i, t in events:
        if kind == 0:
            if timed:
                rb.push(_ref_frame(i), t)
            else:
                rb.push(_ref_frame(i))
        elif kind == 1:
            j = _idx(rb.pop_frame(t if timed else None))
            if j is not None:
                pairs.append((i, j))
        else:
            rb.clear()
    return pairs, rb


@pytest.mark.parametrize("timed", [False, True])
def test_reference_offset_constant_with_jitter_drift_and_clear(timed):
    pairs, rb = _simulate(timed)
    offs = np.array([k - j for k, j in pairs])
    assert len(pairs) > 1500
    mid = len(pairs) // 2
    # offset before and after the clear is the same (clear no longer resets alignment)
    assert abs(np.median(offs[:mid]) - np.median(offs[mid:])) <= 1
    if timed:
        assert offs.max() - offs.min() <= 1  # time alignment absorbs callback jitter
        # 100 ppm over 20 s = 2 ms < one frame; the chosen frame is within half a frame of t_adc
        assert np.all(np.abs(offs - 5) <= 1)


def test_reference_clear_keeps_length_and_partial():
    rb = ReferenceBuffer()
    rb.push(np.ones(FRAME * 3 + 50, np.float32))
    rb.clear()
    assert len(rb) == 3
    rb.push(np.ones(FRAME - 50, np.float32))
    assert len(rb) == 4
    frames = [rb.pop_frame() for _ in range(4)]
    assert not any(f.any() for f in frames[:3])
    assert not frames[3][:50].any() and frames[3][50:].all()


def test_reference_time_mode_skips_old_and_waits_for_future():
    rb = ReferenceBuffer()
    for j in range(10):
        rb.push(_ref_frame(j), 1.0 + j * 0.01)
    assert rb.has_timestamps
    assert not rb.pop_frame(0.5).any() and rb.starved == 1  # nothing due yet
    assert _idx(rb.pop_frame(1.051)) == 5 and rb.skipped == 5
    assert _idx(rb.pop_frame()) == 6  # FIFO fallback without t_adc


def test_mic_converter_frame_times():
    conv = MicConverter(16000)
    frames = conv.process(np.zeros(480, np.float32), t_adc=2.0)
    assert len(frames) == 3
    assert conv.last_frame_times == pytest.approx([2.0, 2.01, 2.02])
    conv.process(np.zeros(160, np.float32))
    assert conv.last_frame_times == [None]


def test_collapse_decoder_loops():
    from claude_code_voice_assistant.speech.stt import _collapse_loops

    loop = "explain every file named calc and " * 5
    assert _collapse_loops("Please " + loop + "end") == "Please explain every file named calc and end"
    assert _collapse_loops("no no I said no") == "no no I said no"  # two repeats are kept
