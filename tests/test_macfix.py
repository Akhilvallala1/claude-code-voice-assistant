"""Regression tests for the first real macOS run (false turns, double speech, clipped audio, cwd errors)."""

from __future__ import annotations

import asyncio
import io

import numpy as np
import pytest

from claude_code_voice_assistant import cli
from claude_code_voice_assistant.audio.aec import FRAME, SR, ReferenceBuffer
from claude_code_voice_assistant.audio.gain import normalize_gain
from claude_code_voice_assistant.audio.io import FileAudioIO, MicConverter, NullAudioIO, PlaybackBuffer
from claude_code_voice_assistant.audio.wavio import write_wav
from claude_code_voice_assistant.brain import FakeBrain, FakeReply
from claude_code_voice_assistant.brain.base import Brain
from claude_code_voice_assistant.config import Config
from claude_code_voice_assistant.session import SessionOptions, VoiceSession
from claude_code_voice_assistant.speech import EnergyVAD, FakeSTT, FakeTTS
from claude_code_voice_assistant.turn import State, TurnConfig


def reader(lines):
    it = iter(lines)
    return lambda: next(it, None)


def _session(brain, audio, stt=None, **opts):
    tts = FakeTTS(16000)
    opts.setdefault("warmup", False)
    so = SessionOptions(**opts)
    out = io.StringIO()
    s = VoiceSession(brain, audio, EnergyVAD(0.02), stt or FakeSTT(["first question"]), tts, so,
                     reference=getattr(audio.playback, "reference", None), out=out)
    return s, tts, out


# ---------------------------------------------------------------- A3 speak exactly once
async def test_only_last_spoken_tag_is_spoken():
    reply = FakeReply(["answer. <spoken>First version.</spoken>", " more text after tools. ",
                       "<spoken>Second version.</spoken>"], tools=[(1, "Bash")])
    s, tts, out = _session(FakeBrain([reply]), NullAudioIO(16000, None, realtime=False))
    await asyncio.wait_for(s.run(reader(["list the files"])), 10)
    # "On it." is the CT-12 audible cue at the first tool use (a status line, not the reply)
    assert [x for x in tts.spoken if x != "On it."] == ["Second version."]
    assert [x for x in s.result.spoken if x != "On it."] == ["Second version."]


async def test_backup_runs_once_when_no_tag():
    reply = FakeReply(["There are three files. ", "They are small. ", "Nothing else."])
    s, tts, _ = _session(FakeBrain([reply]), NullAudioIO(16000, None, realtime=False), max_backup_sentences=2)
    await asyncio.wait_for(s.run(reader(["list the files"])), 10)
    assert tts.spoken == ["There are three files.", "They are small."]


async def test_tag_and_backup_never_both_speak():
    reply = FakeReply(["Long body text that would be a backup. ", "<spoken>Just this.</spoken>"])
    s, tts, _ = _session(FakeBrain([reply]), NullAudioIO(16000, None, realtime=False))
    await asyncio.wait_for(s.run(reader(["list the files"])), 10)
    assert tts.spoken == ["Just this."]


async def test_consecutive_duplicate_sentences_spoken_once():
    reply = FakeReply(["<spoken>There are two files. There are two files!</spoken>"])
    s, tts, _ = _session(FakeBrain([reply]), NullAudioIO(16000, None, realtime=False))
    await asyncio.wait_for(s.run(reader(["list the files"])), 10)
    assert tts.spoken == ["There are two files."]


# ---------------------------------------------------------------- A4 no blank "Claude:" line
async def test_no_blank_claude_line_and_prefix_only_with_text():
    reply = FakeReply(["\n\n", "  ", "<spoken>Two files.</spoken>"], tools=[(0, "Bash")])
    s, tts, out = _session(FakeBrain([reply]), NullAudioIO(16000, None, realtime=False))
    await asyncio.wait_for(s.run(reader(["list the files"])), 10)
    lines = out.getvalue().splitlines()
    assert not any(ln.strip() == "Claude:" for ln in lines)
    assert any(ln.startswith("Claude: Two files.") for ln in lines)
    assert "[tool: Bash]" in out.getvalue()


def test_stub_speech_not_enqueued():
    s, _, _ = _session(FakeBrain(), NullAudioIO(16000, None, realtime=False))
    s._tts_q = asyncio.Queue()
    assert s._enqueue_speech("s", 0) is False
    assert s._enqueue_speech("  ** ", 0) is False
    assert s._enqueue_speech("Two files.", 0) is True


# ---------------------------------------------------------------- A5 tool status default
async def test_tool_status_not_spoken_by_default():
    reply = FakeReply(["<spoken>Done.</spoken>"], tools=[(0, "Bash")])
    s, tts, out = _session(FakeBrain([reply]), NullAudioIO(16000, None, realtime=False))
    await asyncio.wait_for(s.run(reader(["run the tests"])), 10)
    assert "Running a command." not in tts.spoken
    assert "[tool: Bash]" in out.getvalue()


async def test_tool_status_opt_in():
    reply = FakeReply(["<spoken>Done.</spoken>"], tools=[(0, "Bash")])
    s, tts, _ = _session(FakeBrain([reply]), NullAudioIO(16000, None, realtime=False), tool_status=True)
    await asyncio.wait_for(s.run(reader(["run the tests"])), 10)
    assert tts.spoken[0] == "Running a command."
    assert "On it." not in tts.spoken  # the status line replaces the cue


def test_cli_tool_status_flags():
    assert cli.config_from_args(cli.parse(["--no-config"]), env={}).tool_status is False
    assert cli.config_from_args(cli.parse(["--tool-status", "--no-config"]), env={}).tool_status is True


# ---------------------------------------------------------------- A1 warmup never audible
async def test_warmup_ready_is_never_played_or_referenced():
    ref = ReferenceBuffer()
    audio = NullAudioIO(16000, None, ref, realtime=False)
    s, tts, _ = _session(FakeBrain(), audio, warmup=True)
    await asyncio.wait_for(s.run(reader([])), 10)
    assert tts.spoken == ["Ready."]  # synthesized (warms the model) ...
    assert audio.playback.samples_played == 0  # ... but never written to the device
    assert not np.any(ref.pop_frame())


# ---------------------------------------------------------------- A1 preroll
def test_preroll_captures_400ms_before_vad_onset():
    s, _, _ = _session(FakeBrain(), NullAudioIO(16000, None, realtime=False))
    assert s.opts.preroll_ms >= 400
    s.sm.start(0.0)
    t = 0.0
    quiet = np.full(FRAME, 0.005, np.float32)  # below the EnergyVAD threshold: a soft word onset
    loud = np.full(FRAME, 0.3, np.float32)
    for _ in range(100):
        t += 0.01
        s.process_frame(quiet, t)
    for _ in range(40):
        t += 0.01
        s.process_frame(loud, t)
    assert s.sm.state is State.USER_SPEAKING and s._capture is not None
    pre = sum(1 for f in s._capture if float(f.max()) < 0.02)
    assert pre * 10 >= 400


# ---------------------------------------------------------------- A1 capture resampling
def _run_converter(x48: np.ndarray, block: int = 480) -> np.ndarray:
    conv = MicConverter(48000)
    frames = []
    for i in range(0, len(x48) - block + 1, block):
        out = conv.process(x48[i:i + block])
        assert all(len(f) == FRAME for f in out)
        frames += out
    return np.concatenate(frames)


def _tone(freq: float, sr: int, secs: float, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(sr * secs)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_mic_converter_48k_stereo_downmix_and_resample():
    left = _tone(440, 48000, 1.0)
    stereo = np.stack([left, left], axis=1)
    y = _run_converter(stereo)
    assert abs(len(y) - SR) <= 2 * FRAME  # 1 s at 48 kHz -> about 1 s at 16 kHz
    spec = np.abs(np.fft.rfft(y[800:]))
    peak = np.argmax(spec) * SR / len(y[800:])
    assert abs(peak - 440) < 5
    assert 0.4 < np.max(np.abs(y[800:])) < 0.6


def test_mic_converter_averages_channels_not_channel0():
    tone = _tone(300, 48000, 0.5)
    y = _run_converter(np.stack([np.zeros_like(tone), tone], axis=1))  # mic only on channel 1
    assert 0.2 < np.max(np.abs(y[800:])) < 0.3  # mean of channels, not silent channel 0


def test_mic_converter_attenuates_aliasing():
    y = _run_converter(np.stack([_tone(12000, 48000, 0.5)] * 2, axis=1))  # would alias to 4 kHz
    assert np.max(np.abs(y[800:])) < 0.05


def test_mic_converter_44k1_mono():
    conv = MicConverter(44100)
    x = _tone(500, 44100, 1.0)
    out = []
    for i in range(0, len(x) - 441 + 1, 441):
        out += conv.process(x[i:i + 441].reshape(-1, 1))
    assert abs(sum(len(f) for f in out) - SR) <= 2 * FRAME


# ---------------------------------------------------------------- A1 gain
def test_gain_brings_quiet_clip_up():
    x = np.concatenate([np.zeros(SR // 2, np.float32), _tone(200, SR, 1.0, amp=0.02)])
    y = normalize_gain(x)
    assert np.max(np.abs(y)) > 0.06  # boosted (cap 12 dB = x4)
    assert np.max(np.abs(y)) <= 0.0801


def test_gain_does_not_clip_loud_clip():
    x = _tone(200, SR, 1.0, amp=0.95)
    assert np.array_equal(normalize_gain(x), x)
    y = normalize_gain(_tone(200, SR, 1.0, amp=0.08) + _tone(3000, SR, 1.0, amp=0.5) * (np.arange(SR) < 160))
    assert np.max(np.abs(y)) <= 0.9 + 1e-6


def test_gain_leaves_silence_and_faint_noise_alone():
    rng = np.random.default_rng(0)
    noise = (0.001 * rng.standard_normal(SR)).astype(np.float32)
    assert np.array_equal(normalize_gain(noise), noise)
    z = np.zeros(SR, np.float32)
    assert np.array_equal(normalize_gain(z), z)


# ---------------------------------------------------------------- A2 playback pause
def test_playback_pause_keeps_queue_and_outputs_silence():
    ref = ReferenceBuffer()
    pb = PlaybackBuffer(16000, ref)
    pb.write(np.ones(480, np.float32))
    assert np.all(pb.read(160) == 1)
    pb.pause()
    assert not np.any(pb.read(160)) and pb.queued_samples == 320 and pb.is_playing
    pb.resume()
    assert np.all(pb.read(160) == 1) and pb.queued_samples == 160
    pb.pause()
    pb.clear()  # a real barge-in clears and un-pauses
    assert not pb.paused and pb.queued_samples == 0


# ---------------------------------------------------------------- A2 session-level gates
def _speech(secs: float) -> np.ndarray:
    t = np.arange(int(secs * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def _z(secs: float) -> np.ndarray:
    return np.zeros(int(secs * SR), np.float32)


async def test_filler_during_tts_pauses_then_resumes_and_does_not_send(tmp_path):
    # 3 sentences (the tag cap) of 14 words each = 42 words of fake audio
    long = " ".join(f"Sentence {i} has exactly fourteen words in it for timing the fake voice reply." for i in range(3))
    brain = FakeBrain([FakeReply(["<spoken>", long, "</spoken>"])], delay_s=0.01)
    wav = tmp_path / "mic.wav"
    write_wav(wav, np.concatenate([_z(0.3), _speech(0.6), _z(1.4), _speech(0.6), _z(1.0)]), SR)
    audio = FileAudioIO(wav, 16000, tmp_path / "out.wav", ReferenceBuffer(), realtime=True, trailing_silence_s=6)
    tc = TurnConfig(endpoint_ms=400, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=300)
    s, tts, out = _session(brain, audio, FakeSTT(["first question", "okay."]), turn=tc, exit_after_reply=True)
    res = await asyncio.wait_for(s.run(), 30)
    kinds = [k for _, k, _ in res.events]
    assert brain.sent == ["first question"] and brain.interrupts == 0
    assert "barge_check" in kinds and "resume" in kinds and "interrupt" not in kinds
    assert res.rejected == [("okay.", "filler")]
    assert len(tts.spoken) == 3  # the whole answer, once
    assert "[interrupted]" not in out.getvalue()
    played = audio.playback.samples_played
    assert played >= 0.95 * 42 * 0.04 * 16000


async def test_filler_during_tool_use_does_not_interrupt_tool(tmp_path):
    reply = FakeReply(["x "] * 150 + ["<spoken>All done here.</spoken>"], tools=[(0, "Bash")])
    brain = FakeBrain([reply], delay_s=0.02)
    wav = tmp_path / "mic.wav"
    write_wav(wav, np.concatenate([_z(0.3), _speech(0.6), _z(0.8), _speech(0.5), _z(0.5)]), SR)
    audio = FileAudioIO(wav, 16000, None, ReferenceBuffer(), realtime=True, trailing_silence_s=8)
    tc = TurnConfig(endpoint_ms=400, barge_in_ms=300, min_speech_ms=300)
    s, tts, out = _session(brain, audio, FakeSTT(["list the files", "And?"]), turn=tc, exit_after_reply=True)
    res = await asyncio.wait_for(s.run(), 30)
    assert brain.sent == ["list the files"] and brain.interrupts == 0
    assert "done" in brain.log
    assert [x for x in tts.spoken if x != "On it."] == ["All done here."]
    # AEC off: 500 ms barge threshold, so a 0.5 s "And?" may not even open a barge-in check
    assert res.rejected in ([], [("And?", "filler")])


async def test_real_barge_in_phrase_interrupts_and_sends(tmp_path):
    long = " ".join(f"Sentence {i} has exactly ten words in it for timing." for i in range(6))
    brain = FakeBrain([FakeReply(["<spoken>", long, "</spoken>"]), FakeReply(["<spoken>Here they are.</spoken>"])],
                      delay_s=0.01)
    wav = tmp_path / "mic.wav"
    # AEC off raises the barge threshold to 500 ms (CT-01), so the barge-in needs > 0.5 s of speech
    write_wav(wav, np.concatenate([_z(0.3), _speech(0.6), _z(1.4), _speech(1.2), _z(1.0)]), SR)
    audio = FileAudioIO(wav, 16000, None, ReferenceBuffer(), realtime=True, trailing_silence_s=6)
    tc = TurnConfig(endpoint_ms=400, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=300)
    s, tts, out = _session(brain, audio, FakeSTT(["first question", "stop, list the files"]), turn=tc,
                           exit_after_reply=True)
    res = await asyncio.wait_for(s.run(), 30)
    assert brain.sent == ["first question", "stop, list the files"]
    assert tts.spoken[-1] == "Here they are."
    assert res.rejected == []


# ---------------------------------------------------------------- A0 cwd / connect errors
def test_missing_cwd_is_one_line_exit_2(tmp_path, capsys, monkeypatch):
    called = []
    monkeypatch.setattr(cli, "build_session", lambda cfg: called.append(cfg))
    missing = tmp_path / "nope"
    rc = cli.main(["--cwd", str(missing), "--no-config"])
    err = capsys.readouterr().err
    assert rc == 2 and not called
    assert err.strip() == f"claude-talk: --cwd folder not found: {missing}"
    assert "Traceback" not in err


def test_relative_cwd_is_resolved(tmp_path, monkeypatch):
    (tmp_path / "proj").mkdir()
    monkeypatch.chdir(tmp_path)
    cfg = Config(cwd="proj")
    assert cli.check_cwd(cfg) is None and cfg.cwd == str((tmp_path / "proj").resolve())
    cfg = Config(cwd=".")
    assert cli.check_cwd(cfg) is None and cfg.cwd == str(tmp_path.resolve())
    (tmp_path / "file.txt").write_text("x")
    assert cli.check_cwd(Config(cwd="file.txt")) is not None  # a file is not a folder


def test_connect_failure_is_one_friendly_line(tmp_path, capsys, monkeypatch):
    from claude_agent_sdk import CLIConnectionError

    class FailingBrain(Brain):
        session_id = None

        async def connect(self):
            raise CLIConnectionError("Failed to start Claude Code: boom")

        async def send(self, text):  # pragma: no cover
            yield None

        async def interrupt(self):
            pass

        async def close(self):
            pass

    def build(cfg):
        s = VoiceSession(FailingBrain(), None, None, None, None, SessionOptions(warmup=False), out=io.StringIO())
        return s, reader([])

    monkeypatch.setattr(cli, "build_session", build)
    rc = cli.main(["--cwd", str(tmp_path), "--no-config", "--text"])
    err = capsys.readouterr().err
    assert rc == 2
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1 and "Traceback" not in err
    assert lines[0].startswith("claude-talk: could not connect to Claude Code: Failed to start Claude Code: boom")
    assert "claude setup-token" in lines[0] and "--cwd" in lines[0]


@pytest.mark.parametrize("exc_name", ["CLINotFoundError"])
def test_cli_not_found_is_connect_error(exc_name):
    import claude_agent_sdk

    assert cli._is_connect_error(getattr(claude_agent_sdk, exc_name)("claude not found"))
