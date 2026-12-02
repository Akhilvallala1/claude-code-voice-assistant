"""Regression tests for the QA review of 38a7a8f (CT-01..CT-25, spoken slash commands).

Each test fails on the 38a7a8f behavior and passes now. Fakes only (no models, no Claude).
"""

from __future__ import annotations

import asyncio
import io
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from claude_code_voice_assistant.brain import FakeBrain, FakeReply
from claude_code_voice_assistant.brain.base import Brain, TextDelta, TurnDone
from claude_code_voice_assistant.session import SessionOptions, VoiceSession
from claude_code_voice_assistant.speech import FakeSTT, FakeTTS
from claude_code_voice_assistant.text.echo import SpokenEchoGuard, substring_match
from claude_code_voice_assistant.turn import (
    Cancelled,
    InterruptBrain,
    SendToBrain,
    State,
    TurnConfig,
    TurnStateMachine,
    gate_transcript,
    is_cancel_intent,
)

ROOT = Path(__file__).resolve().parents[1]


def reader(lines):
    it = iter(lines)
    return lambda: next(it, None)


def text_session(brain, **opts):
    out = io.StringIO()
    so = SessionOptions(warmup=False, **opts)
    s = VoiceSession(brain, None, None, None, FakeTTS(16000), so, out=out)
    return s, out


# ------------------------------------------------------------------ CT-01 echo
def test_ct01_prefix_and_substring_of_played_sentence_is_echo():
    spoken = ("I looked at the project and found one small Python file. The main function adds two numbers "
              "and returns the result.")
    assert substring_match("I looked at the project", spoken)
    assert substring_match("the main function adds", spoken)
    g = SpokenEchoGuard()
    g.record(spoken, 0.0)
    g.note_playback(5.0)
    assert g.check("I looked at the project.", 5.6).is_echo  # onset inside the ~700 ms tail
    assert g.check("The main function.", 5.5).is_echo  # prefix of the second sentence
    assert not g.check("How many tests are there?", 20.0).is_echo


def _drive(sm, speech_s, t, speech=True):
    acts = []
    for _ in range(int(speech_s * 100)):
        t += 0.01
        acts += sm.on_frame(speech, t)
    return acts, t


def test_ct01_listening_holdoff_after_playout():
    sm = TurnStateMachine(TurnConfig(min_speech_ms=100, post_playout_holdoff_ms=400))
    sm.start(0.0)
    sm._go(State.SPEAKING, 0.0)
    sm.on_reply_finished(1.0)
    acts, t = _drive(sm, 0.3, 1.0)  # tail echo right after playout: ignored
    assert sm.state is State.LISTENING and not acts
    acts, t = _drive(sm, 0.1, t, speech=False)
    acts, t = _drive(sm, 0.3, t)  # after the hold: a real utterance
    assert sm.state is State.USER_SPEAKING


def test_ct01_no_aec_barge_needs_interrupt_word():
    assert gate_transcript("I looked at the project", barge=True, require_interrupt_word=True) == "no_interrupt_word"
    assert gate_transcript("Stop, just tell me how many files", barge=True, require_interrupt_word=True) is None


def test_ct01_aec_backend_failure_is_fatal_in_speaker_mode(monkeypatch):
    from claude_code_voice_assistant import cli
    from claude_code_voice_assistant.audio import aec as aecmod
    from claude_code_voice_assistant.audio import io as iomod
    from claude_code_voice_assistant.config import Config

    class FakeDev:
        def __init__(self, sr, ref, *a):
            from claude_code_voice_assistant.audio.io import PlaybackBuffer

            self.playback = PlaybackBuffer(sr, ref)

    monkeypatch.setattr(iomod, "SoundDeviceAudioIO", FakeDev)
    monkeypatch.setattr(iomod, "output_device_name", lambda d=None: "MacBook Pro Speakers")
    monkeypatch.setattr(aecmod, "make_echo_canceller", lambda *a, **k: aecmod.NullEchoCanceller())
    cfg = Config(fake=False, headphones=True)
    monkeypatch.setattr("claude_code_voice_assistant.speech.build_engines",
                        lambda c, log=None: (None, FakeSTT(), FakeTTS(16000)))
    monkeypatch.setattr("claude_code_voice_assistant.brain.make_brain", lambda kind, bo: FakeBrain())
    with pytest.raises(cli.AudioSetupError, match="force-headphones"):
        cli.build_session(cfg)
    # an intentional no-AEC choice is allowed
    cfg2 = Config(fake=False, headphones=True, force_headphones=True)
    cli.build_session(cfg2)


# ------------------------------------------------------------------ CT-03 stop
@pytest.mark.parametrize("t", ["Stop.", "Cancel.", "Wait.", "No.", "Never mind.", "Hold on.", "stop it", "no wait"])
def test_ct03_cancel_words_accepted_in_barge(t):
    assert is_cancel_intent(t)
    assert gate_transcript(t, barge=True) is None


def test_ct03_real_request_after_stop_is_not_cancel():
    assert not is_cancel_intent("Stop, just tell me how many files")
    assert gate_transcript("Stop, just tell me how many files", barge=True) is None


def _barge(sm, text, t0):
    sm.on_transcript("delete the build folder", t0, gate=False)
    acts, t = _drive(sm, 0.4, t0)
    acts, t = _drive(sm, 0.7, t, speech=False)
    return sm.on_transcript(text, t + 0.01)


def test_ct03_stop_during_thinking_interrupts_and_sends_nothing():
    sm = TurnStateMachine(TurnConfig(barge_in_ms=300))
    sm.start(0.0)
    sm._go(State.THINKING, 0.0)
    acts = _barge(sm, "Stop.", 0.0)
    assert InterruptBrain(carry_ok=False) in acts and sm.state is State.INTERRUPTING
    acts = sm.on_drain_complete(5.0)
    assert any(isinstance(a, Cancelled) for a in acts)
    assert not any(isinstance(a, SendToBrain) for a in acts)
    assert sm.state is State.LISTENING


def test_ct03_correction_with_interrupt_word_is_not_merged():
    sm = TurnStateMachine(TurnConfig(barge_in_ms=300))
    sm.start(0.0)
    sm._go(State.THINKING, 0.0)
    acts = _barge(sm, "no wait, list the files instead", 0.0)
    assert InterruptBrain(carry_ok=False) in acts
    assert SendToBrain("no wait, list the files instead") in sm.on_drain_complete(5.0)


async def test_ct03_session_stop_in_thinking_sends_only_original():
    brain = FakeBrain([FakeReply(["thinking "] * 200 + ["<spoken>late</spoken>"])], delay_s=0.02)
    s, out = text_session(brain)
    s._loop = asyncio.get_running_loop()
    s._tts_q = asyncio.Queue()
    s.sm.start(0.0)
    s._handle(s.sm.submit_text("delete the build folder and all generated files", 0.0))
    await asyncio.sleep(0.1)
    s._handle(s.sm._barge_check(0.2))
    s.sm._barge_ended = True
    s._handle(s.sm.on_transcript("Stop.", 0.5))
    for _ in range(100):
        await asyncio.sleep(0.02)
        if s.sm.state is State.LISTENING:
            break
    assert s.sm.state is State.LISTENING
    assert brain.sent == ["delete the build folder and all generated files"]
    assert "Okay, stopped." in s.result.spoken
    assert "[merged" not in out.getvalue()


# ------------------------------------------------------------------ CT-07 hang
class NeverDone(Brain):
    def __init__(self):
        self.sent, self.resets = [], 0
        self.session_id = "s"

    async def connect(self):
        pass

    async def send(self, text):
        self.sent.append(text)
        if len(self.sent) == 1:
            while True:  # a stalled turn: no events at all, ignores interrupt
                await asyncio.sleep(0.05)
        yield TextDelta("<spoken>Fine.</spoken>")
        yield TurnDone("s")

    async def interrupt(self):
        pass

    async def reset(self):
        self.resets += 1

    async def close(self):
        pass


async def test_ct07_turn_without_result_recovers_after_timeout():
    b = NeverDone()
    s, out = text_session(b, turn_timeout_s=0.6, thinking_notice_s=0.3)
    b_lines = iter(["first request please", "second request please", None])

    def rd():
        # the second line only once the session is back in LISTENING
        return next(b_lines)

    res = await asyncio.wait_for(s.run(rd), 15)
    assert b.sent == ["first request please", "second request please"]
    assert b.resets == 1
    assert "[error]" in out.getvalue() and "still working" in out.getvalue()
    assert res.reason == "eof"


async def test_ct07_exception_after_stream_releases_session(monkeypatch):
    import claude_code_voice_assistant.session as sm

    class Boom(sm.SentenceSplitter):
        def feed(self, t):
            raise ValueError("injected")

    monkeypatch.setattr(sm, "SentenceSplitter", Boom)
    s, out = text_session(FakeBrain())
    t0 = time.monotonic()
    res = await asyncio.wait_for(s.run(reader(["hello there friend", "second question please", None])), 6)
    assert s.brain.sent == ["hello there friend", "second question please"]
    assert "[error] ValueError: injected" in out.getvalue()
    assert res.reason == "eof" and time.monotonic() - t0 < 4


# ------------------------------------------------------------------ CT-13 confirm
async def test_ct13_bash_under_accept_edits_needs_spoken_yes():
    reply = FakeReply(["<spoken>Done.</spoken>"], tools=[(0, "Bash")])
    brain = FakeBrain([reply, FakeReply(["<spoken>ok</spoken>"], tools=[(0, "Edit")])])
    s, out = text_session(brain, confirm_tools=True)
    await asyncio.wait_for(s.run(reader(["delete the build folder", "yes do it", "edit the readme please", "no",
                                         None])), 10)
    assert brain.log.count("tool:Bash:allow") == 1
    assert "tool:Edit:deny" in brain.log
    assert any("wants to run a command" in x for x in s.result.spoken)
    assert brain.sent == ["delete the build folder", "edit the readme please"]  # answers are not turns


async def test_ct13_no_answer_denies():
    brain = FakeBrain([FakeReply(["<spoken>Done.</spoken>"], tools=[(0, "Bash")])])
    s, _ = text_session(brain, confirm_tools=True, confirm_timeout_s=0.3)
    s._loop = asyncio.get_running_loop()
    s._tts_q = asyncio.Queue()
    assert await s.confirm_tool("Bash", {"command": "rm -rf build"}) is False
    assert await s.confirm_tool("Read", {}) is True


def test_ct13_bypass_refused_without_flag():
    from claude_code_voice_assistant.cli import check_mode_safety
    from claude_code_voice_assistant.config import Config

    assert "voice-risk" in check_mode_safety(Config(permission_mode="bypassPermissions"), env={})
    assert check_mode_safety(Config(permission_mode="bypassPermissions", i_understand_voice_risk=True), env={}) is None


def test_ct11_non_plan_refused_from_claude_code():
    from claude_code_voice_assistant.cli import check_mode_safety
    from claude_code_voice_assistant.config import Config

    env = {"CLAUDECODE": "1"}
    assert "permission-mode acceptEdits" in check_mode_safety(Config(permission_mode="acceptEdits"), env=env)
    # NF-06: no override from inside Claude Code
    assert check_mode_safety(Config(permission_mode="acceptEdits", allow_unsafe_mode_from_talk=True), env=env)
    for kw in ({"project_settings": True}, {"confirm_tools": False}, {"allow_unsafe_mode_from_talk": True},
               {"i_understand_voice_risk": True}, {"permission_mode": "bypassPermissions",
                                                   "i_understand_voice_risk": True}):
        err = check_mode_safety(Config(**kw), env=env)
        assert err and "\n" not in err, kw
        assert check_mode_safety(Config(fake=True, **kw), env=env), kw
    assert check_mode_safety(Config(), env=env) is None


# ------------------------------------------------------------------ spoken slash commands
async def test_slash_allowlisted_command_is_sent_as_slash():
    brain = FakeBrain()
    s, out = text_session(brain)
    await asyncio.wait_for(s.run(reader(["One code review.", None])), 10)
    assert brain.sent == ["/code-review"]
    assert "[command: /code-review]" in out.getvalue()


async def test_slash_custom_command_needs_confirmation():
    brain = FakeBrain()
    brain.slash_commands = ["danger", "code-review"]
    s, out = text_session(brain)
    await asyncio.wait_for(s.run(reader(["run danger", "no", None])), 10)
    assert brain.sent == []  # never ran without a yes
    brain2 = FakeBrain()
    brain2.slash_commands = ["danger"]
    s2, _ = text_session(brain2)
    await asyncio.wait_for(s2.run(reader(["run danger", "yes, do it", None])), 10)
    assert brain2.sent == ["/danger"]
    brain3 = FakeBrain()  # R3-03: a bare "yes" cancels
    brain3.slash_commands = ["danger"]
    s3, _ = text_session(brain3)
    await asyncio.wait_for(s3.run(reader(["run danger", "yes", None])), 10)
    assert brain3.sent == [] and any("Say yes, do it to confirm" in x for x in s3.result.spoken)


async def test_slash_clear_needs_confirmation_and_plain_requests_pass():
    brain = FakeBrain()
    s, _ = text_session(brain)
    await asyncio.wait_for(s.run(reader(["slash clear", "run the tests", None])), 10)
    # "/clear" asked; "run the tests" is not a yes, so it is a normal request and drops it
    assert brain.sent == ["run the tests"]
    assert s._slot is None


def test_slash_echo_of_tts_is_rejected():
    g = SpokenEchoGuard()
    g.record("You can run code review to check the changes.", 0.0)
    g.note_playback(2.0)
    assert g.check("run code review", 2.5).is_echo


# ------------------------------------------------------------------ CT-10 latency privacy
async def test_ct10_latency_log_has_no_content_and_is_private(tmp_path):
    log = tmp_path / "lat.jsonl"
    s, _ = text_session(FakeBrain(), latency_log=log)
    await asyncio.wait_for(s.run(reader(["list the files please", None])), 10)
    txt = log.read_text()
    for k in ('"transcript"', '"reply"', '"spoken"'):
        assert k not in txt
    if os.name != "nt":
        assert (log.stat().st_mode & 0o777) == 0o600


# ------------------------------------------------------------------ CT-14..18 CLI
def _cli(args, **kw):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(kw.pop("env", {}))
    return subprocess.run([sys.executable, "-m", "claude_code_voice_assistant", *args], capture_output=True,
                          text=True, env=env, timeout=60, **kw)


def test_ct14_version_matches_pyproject():
    import re

    from claude_code_voice_assistant import __version__

    pv = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    assert __version__ == pv
    assert _cli(["--version"]).stdout.strip() == f"claude-talk {pv}"


def test_ct15_missing_and_bad_wav_one_line_exit_2(tmp_path):
    r = _cli(["--fake", "--no-config", "--wav", str(tmp_path / "nope.wav")])
    assert r.returncode == 2 and "Traceback" not in r.stderr and "not found" in r.stderr
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav at all")
    r = _cli(["--fake", "--no-config", "--wav", str(bad)])
    assert r.returncode == 2 and "Traceback" not in r.stderr and "wav" in r.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_ct16_ctrl_c_in_text_mode_exits_fast():
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    p = subprocess.Popen([sys.executable, "-m", "claude_code_voice_assistant", "--fake", "--text", "--no-config"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    time.sleep(3.0)
    p.send_signal(signal.SIGINT)
    t0 = time.monotonic()
    try:
        p.wait(5)
    finally:
        p.kill()
    assert time.monotonic() - t0 < 1.5


def test_ct17_and_ct18_fake_wav_replies_and_cleans_temp(tmp_path):
    from claude_code_voice_assistant.audio.wavio import write_wav

    sr = 16000
    t = np.arange(int(0.8 * sr)) / sr
    wav = tmp_path / "q.wav"
    write_wav(wav, np.concatenate([np.zeros(sr // 2), 0.3 * np.sin(2 * np.pi * 200 * t), np.zeros(sr)])
              .astype(np.float32), sr)
    td = tmp_path / "tmp"
    td.mkdir()
    r = _cli(["--fake", "--no-config", "--wav", str(wav)], env={"TMPDIR": str(td)})
    assert r.returncode == 0, r.stderr
    assert "Claude:" in r.stdout  # CT-18: FakeSTT default is a real request
    assert not [p for p in td.iterdir() if p.name.startswith("claude-talk-")]  # CT-17
