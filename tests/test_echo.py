"""Self-echo guard, built-in speaker detection, and 'only the short summary is spoken' (0.1.2)."""

from __future__ import annotations

import asyncio
import io

import numpy as np
import pytest

from claude_code_voice_assistant import cli
from claude_code_voice_assistant.audio.aec import NullEchoCanceller, ReferenceBuffer
from claude_code_voice_assistant.audio.io import (
    FileAudioIO,
    NullAudioIO,
    headphones_aec_decision,
    is_builtin_speaker,
)
from claude_code_voice_assistant.audio.wavio import write_wav
from claude_code_voice_assistant.brain import FakeBrain, FakeReply
from claude_code_voice_assistant.config import Config
from claude_code_voice_assistant.prompts import spoken_system_prompt
from claude_code_voice_assistant.session import SessionOptions, VoiceSession
from claude_code_voice_assistant.speech import EnergyVAD, FakeSTT, FakeTTS
from claude_code_voice_assistant.text.echo import SpokenEchoGuard, echo_score
from claude_code_voice_assistant.text.spoken import NOTHING_SPEAKABLE, backup_speech, speakable_tag
from claude_code_voice_assistant.turn import TurnConfig

SR = 16000
VEIL = ("Veil is your privacy firewall for computer-use AI agents, built for the Meta hackathon. "
        "It masks every screenshot before the model sees it.")
MAC_ECHOES = [
    ("Fail as your privacy.", VEIL),
    ("That sounded like this.", "That sounded like the start of my own last reply coming back through the "
     "microphone, so I think the speaker is feeding into the mic again."),
    ("Yes, that was my own.", "Yes, that was my own voice echoing back again."),
    ("Sil echoing, I'll stay quiet.", "Still echoing. I'll stay quiet now until you give me a task."),
]
FOLLOW_UPS = ["What is the over-masking number?", "List the files in this folder", "Which one is the biggest file?",
              "Tell me more about the hackathon", "How does it mask the screenshots?"]

VEIL_BODY = """# Veil

I'll read the README and summarize the project.

| metric | value |
|---|---|
| over-masking | 3.1% |
| leaked PII | 0 |

## How it works
- Screenshots are intercepted by `veil/proxy.py`.
- Each frame is OCR'd and masked.

```python
def mask(img):
    return redact(img)
```

Veil is your privacy firewall for computer-use AI agents. It masks every screenshot. It was built for a hackathon.
"""


# ---------------------------------------------------------------- matcher
@pytest.mark.parametrize("heard,spoken", MAC_ECHOES)
def test_real_mac_echoes_match(heard, spoken):
    g = SpokenEchoGuard(clock=lambda: 0.0)
    g.record(spoken, 0.0)
    m = g.check(heard, 2.0)
    assert m.is_echo and m.score >= 0.65


@pytest.mark.parametrize("q", FOLLOW_UPS)
def test_real_follow_ups_do_not_match(q):
    g = SpokenEchoGuard()
    g.record(VEIL, 0.0)
    assert not g.check(q, 2.0).is_echo, echo_score(q, VEIL)


def test_window_expiry_and_tail():
    g = SpokenEchoGuard(window_s=30.0, echo_tail_s=1.5)
    g.record("Yes, that was my own voice echoing back again.", 0.0)
    g.note_playback(5.0)  # playback ends at 5 s
    assert g.check("Yes, that was my own.", 6.4).is_echo  # inside the tail
    assert g.check("Yes, that was my own.", 20.0).is_echo  # inside the 30 s window
    assert not g.check("Yes, that was my own.", 36.0).is_echo  # 31 s after playback ended


def test_tail_keeps_old_text_while_still_playing():
    g = SpokenEchoGuard(window_s=5.0, echo_tail_s=1.5)
    g.record(VEIL, 0.0)
    g.note_playback(39.5)  # a very long reply is still audible
    assert g.check("Fail as your privacy.", 40.0).is_echo


def test_empty_guard_never_matches():
    assert not SpokenEchoGuard().check("hello there friend", 1.0).is_echo


# ---------------------------------------------------------------- session reject path
def reader(lines):
    it = iter(lines)
    return lambda: next(it, None)


def _speech(secs):
    t = np.arange(int(secs * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def _z(secs):
    return np.zeros(int(secs * SR), np.float32)


def _wav_session(tmp_path, brain, stt_texts, segments, end_phrases=("goodbye",)):
    wav = tmp_path / "mic.wav"
    write_wav(wav, np.concatenate(segments), SR)
    audio = FileAudioIO(wav, SR, tmp_path / "out.wav", ReferenceBuffer(), realtime=True, trailing_silence_s=4)
    tc = TurnConfig(endpoint_ms=400, barge_in_ms=300, barge_in_grace_ms=300, min_speech_ms=300,
                    end_phrases=end_phrases)
    out = io.StringIO()
    so = SessionOptions(turn=tc, warmup=False, exit_after_reply=True)
    tts = FakeTTS(SR)
    s = VoiceSession(brain, audio, EnergyVAD(0.02), FakeSTT(list(stt_texts)), tts, so,
                     aec=NullEchoCanceller(), reference=audio.playback.reference, out=out)
    return s, tts, out


async def test_session_rejects_echo_of_just_spoken_reply(tmp_path):
    """--headphones + Null AEC: the mic hears the summary; the garbled echo must not reach the brain."""
    brain = FakeBrain([FakeReply([VEIL_BODY.split("Veil is your")[0], f"<spoken>{VEIL}</spoken>"])], delay_s=0.0)
    # 1st utterance = user's question; 2nd = echo heard after the reply finished playing
    segs = [_z(0.3), _speech(0.6), _z(3.5), _speech(0.8), _z(1.0)]
    s, tts, out = _wav_session(tmp_path, brain, ["Tell me about this project", "Fail as your privacy."], segs)
    res = await asyncio.wait_for(s.run(), 30)
    assert brain.sent == ["Tell me about this project"]
    assert brain.interrupts == 0
    assert ("Fail as your privacy.", "echo") in res.rejected
    assert "[ignored: 'Fail as your privacy.' (echo)]" in out.getvalue()


async def test_echo_during_playback_resumes_without_interrupt(tmp_path):
    long = ("Veil is your privacy firewall for computer-use AI agents, built for the Meta hackathon and tested "
            "on many real screenshots. It masks every screenshot before the model sees it, so private data stays "
            "on your machine. The over-masking rate is about three percent in the current benchmark run.")
    brain = FakeBrain([FakeReply(["<spoken>", long, "</spoken>"])], delay_s=0.01)
    segs = [_z(0.3), _speech(0.6), _z(1.4), _speech(0.6), _z(1.0)]
    s, tts, out = _wav_session(tmp_path, brain, ["Tell me about this project", "Veil is your privacy firewall"],
                               segs)
    res = await asyncio.wait_for(s.run(), 30)
    kinds = [k for _, k, _ in res.events]
    assert brain.sent == ["Tell me about this project"] and brain.interrupts == 0
    assert "barge_check" in kinds and "resume" in kinds and "interrupt" not in kinds
    assert res.rejected and res.rejected[0][1] == "echo"


async def test_end_phrase_is_never_echo(tmp_path):
    brain = FakeBrain([FakeReply(["<spoken>Okay, say goodbye when you are done.</spoken>"])])
    segs = [_z(0.3), _speech(0.6), _z(2.5), _speech(0.6), _z(1.0)]
    s, tts, out = _wav_session(tmp_path, brain, ["Tell me about this project", "goodbye"], segs)
    res = await asyncio.wait_for(s.run(), 30)
    assert res.reason == "end_phrase"


async def test_text_mode_follow_up_not_rejected():
    brain = FakeBrain([FakeReply([f"<spoken>{VEIL}</spoken>"]), FakeReply(["<spoken>Three percent.</spoken>"])])
    s = VoiceSession(brain, NullAudioIO(SR, None, realtime=False), None, None, FakeTTS(SR),
                     SessionOptions(warmup=False), out=io.StringIO())
    await asyncio.wait_for(s.run(reader(["tell me about veil", "What is the over-masking number?"])), 10)
    assert brain.sent == ["tell me about veil", "What is the over-masking number?"]


# ---------------------------------------------------------------- fast echo-loop (no models)
async def test_fake_echo_loop_sends_nothing(tmp_path):
    """CI version of scripts/sim_echo.py: after one long reply, 3 echo utterances all get rejected."""
    brain = FakeBrain([FakeReply([VEIL_BODY, "<spoken>Veil is your privacy firewall for computer-use AI agents. "
                                  "It masks every screenshot.</spoken>"])])
    segs = [_z(0.3), _speech(0.6), _z(2.5), _speech(0.7), _z(0.8), _speech(0.7), _z(0.8), _speech(0.7), _z(1.0)]
    s, tts, out = _wav_session(tmp_path, brain, ["Tell me about this project", "Fail as your privacy.",
                                                 "It masks every screen shot.", "Veil is your privacy"], segs)
    res = await asyncio.wait_for(s.run(), 30)
    assert brain.sent == ["Tell me about this project"]
    assert [r for _, r in res.rejected] == ["echo", "echo", "echo"]
    for t in tts.spoken:
        assert "|" not in t and "#" not in t and "def " not in t and "over-masking" not in t
    assert len(tts.spoken) <= 3


# ---------------------------------------------------------------- spoken summary only
def test_backup_of_long_markdown_is_short_and_sanitized():
    sp = backup_speech(VEIL_BODY)
    assert "3.1" not in sp and "leaked" not in sp and "|" not in sp and "mask(img)" not in sp
    from claude_code_voice_assistant.text.splitter import SentenceSplitter

    s = SentenceSplitter(10_000)
    assert len(s.feed(sp) + s.flush()) <= 2


def test_backup_nothing_speakable():
    assert backup_speech("| a | b |\n|---|---|\n| 1 | 2 |\n```\ncode\n```") == NOTHING_SPEAKABLE


def test_speakable_tag_strips_table_and_code():
    t = speakable_tag("Here it is.\n| a | b |\n|---|---|\n| x1 | y2 |\n```py\nprint(1)\n```\nDone.")
    assert "|" not in t and "x1" not in t and "print" not in t
    assert "Here it is." in t and "Done." in t


def test_speakable_tag_caps_length():
    t = speakable_tag(" ".join(["This is one rather long sentence about the project."] * 30))
    assert len(t) <= 600 and t.endswith(".")


async def test_oversized_tag_capped_to_three_sentences():
    tag = " ".join(f"Point number {i} is said here." for i in range(8))
    brain = FakeBrain([FakeReply([VEIL_BODY, f"<spoken>{tag}</spoken>"])])
    tts = FakeTTS(SR)
    s = VoiceSession(brain, NullAudioIO(SR, None, realtime=False), None, None, tts,
                     SessionOptions(warmup=False), out=io.StringIO())
    await asyncio.wait_for(s.run(reader(["tell me"])), 10)
    assert len(tts.spoken) == 3


async def test_missing_tag_long_markdown_speaks_at_most_two_sentences():
    brain = FakeBrain([FakeReply([VEIL_BODY])])
    tts = FakeTTS(SR)
    s = VoiceSession(brain, NullAudioIO(SR, None, realtime=False), None, None, tts,
                     SessionOptions(warmup=False), out=io.StringIO())
    await asyncio.wait_for(s.run(reader(["tell me"])), 10)
    assert 1 <= len(tts.spoken) <= 2
    assert not any("|" in t or "3.1" in t or "redact" in t for t in tts.spoken)


def test_prompt_mandates_tag():
    p = spoken_system_prompt("end")
    assert "MANDATORY" in p and "Never omit it" in p and "microphone" in p


# ---------------------------------------------------------------- built-in speakers
@pytest.mark.parametrize("name", ["MacBook Pro Speakers", "MacBook Air Speakers", "iMac Speakers",
                                  "Mac mini Speakers", "Mac Studio Speakers", "Built-in Output",
                                  "Built-in Speakers", "MacBook Pro-Lautsprecher Built-in Output"])
def test_builtin_speakers_detected(name):
    assert is_builtin_speaker(name)


@pytest.mark.parametrize("name", ["AirPods Pro", "External Headphones", "USB Headset", "DisplayPort",
                                  "LG HDR 4K (DisplayPort)", "BlackHole 2ch", "", None])
def test_not_builtin_speakers(name):
    assert not is_builtin_speaker(name)


def test_transport_builtin():
    assert is_builtin_speaker("Speakers", transport="built-in")
    assert not is_builtin_speaker("External Headphones", transport="built-in")


def test_headphones_decision():
    msgs: list[str] = []
    assert headphones_aec_decision(False, False, "MacBook Pro Speakers", msgs.append) is True and not msgs
    assert headphones_aec_decision(True, False, "AirPods Pro", msgs.append) is False and not msgs
    assert headphones_aec_decision(True, False, None, msgs.append) is False and not msgs  # unknown: no warning
    assert headphones_aec_decision(True, False, "MacBook Pro Speakers", msgs.append) is True
    assert "laptop speakers" in msgs[-1] and "Turning AEC back on" in msgs[-1]
    assert headphones_aec_decision(True, True, "MacBook Pro Speakers", msgs.append) is False
    assert "--force-headphones" in msgs[-1]


def test_cli_force_headphones_flag_and_decision(capsys):
    ns = cli.parse(["--headphones", "--force-headphones", "--no-config"])
    cfg = cli.config_from_args(ns, env={})
    assert cfg.headphones and cfg.force_headphones
    assert cli.live_aec_enabled(cfg, "MacBook Air Speakers") is False
    cfg2 = Config(headphones=True)
    assert cli.live_aec_enabled(cfg2, "MacBook Air Speakers") is True
    assert "laptop speakers" in capsys.readouterr().err
    assert cli.live_aec_enabled(cfg2, "External Headphones") is False
    assert cli.live_aec_enabled(cfg2, None) is False
    assert capsys.readouterr().err == ""


def test_garbled_echo_while_playing_uses_lower_threshold():
    """Real sim transcript: 'Vale is your pride.' (0.62) is echo while Claude is audible, not 31 s later."""
    g = SpokenEchoGuard()
    g.record(VEIL, 0.0)
    g.note_playback(5.0)
    assert g.check("Vale is your pride.", 5.5).is_echo
    assert not g.check("Vale is your pride.", 10.0).is_echo
    assert not g.check("How does it mask the screenshots?", 10.0).is_echo


async def test_real_barge_in_still_interrupts_with_guard(tmp_path):
    """A real request that keeps going after playback pauses is not echo, even with AEC off."""
    long = " ".join(f"Sentence {i} has exactly fourteen words in it for timing the fake voice reply." for i in range(3))
    brain = FakeBrain([FakeReply(["<spoken>", long, "</spoken>"]), FakeReply(["<spoken>Three files.</spoken>"])],
                      delay_s=0.01)
    segs = [_z(0.3), _speech(0.6), _z(1.4), _speech(1.5), _z(1.5)]
    s, tts, out = _wav_session(tmp_path, brain, ["first question", "stop, how many files are there"], segs)
    res = await asyncio.wait_for(s.run(), 30)
    assert brain.sent == ["first question", "stop, how many files are there"]
    assert not [r for _, r in res.rejected if r == "echo"]


def test_numbers_and_repetition_hallucination():
    g = SpokenEchoGuard()
    g.record("The over-masking rate is about three percent.", 0.0)
    g.note_playback(3.0)
    assert g.check("3%. 3%. 4%. 4%. 4%. 4%. 4%. 4%.", 3.5).is_echo
    assert not g.check("What is the over-masking number?", 10.0).is_echo


async def test_aec_off_garbled_fragment_that_stops_with_the_pause_is_echo(tmp_path):
    """Real sim fragment 'D. fire wolfer' (text score 0.28): no speech after the pause -> echo."""
    long = " ".join(f"Sentence {i} has exactly fourteen words in it for timing the fake voice reply." for i in range(3))
    brain = FakeBrain([FakeReply(["<spoken>", long, "</spoken>"])], delay_s=0.01)
    segs = [_z(0.3), _speech(0.6), _z(1.4), _speech(0.5), _z(1.0)]
    s, tts, out = _wav_session(tmp_path, brain, ["first question", "D. fire wolfer"], segs)
    res = await asyncio.wait_for(s.run(), 30)
    assert brain.sent == ["first question"] and brain.interrupts == 0
    # rejected as echo, or never even became a barge-in (AEC off: 500 ms barge threshold)
    assert all(r in ("echo", "no_interrupt_word") for _, r in res.rejected)
