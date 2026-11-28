from __future__ import annotations

import pytest

from claude_code_voice_assistant.turn import (
    EndSession,
    InterruptBrain,
    PausePlayback,
    ResumePlayback,
    SendToBrain,
    State,
    StopPlayback,
    TurnConfig,
    TurnStateMachine,
    UtteranceDiscarded,
    UtteranceEnded,
    UtteranceStarted,
    gate_transcript,
    is_end_phrase,
)


class Driver:
    """Feeds 10 ms frames with a deterministic clock."""

    def __init__(self, **cfg):
        cfg.setdefault("endpoint_ms", 450)  # most tests were written for a shorter endpoint
        self.sm = TurnStateMachine(TurnConfig(**cfg))
        self.t = 0.0
        self.actions: list = []
        self.sm.start(self.t)

    def frames(self, speech: bool, ms: float) -> list:
        out = []
        for _ in range(int(round(ms / 10))):
            self.t = round(self.t + 0.01, 6)
            out += self.sm.on_frame(speech, self.t)
        self.actions += out
        return out

    def call(self, name, *args):
        acts = getattr(self.sm, name)(*args, self.t)
        self.actions += acts
        return acts


def kinds(actions):
    return [type(a) for a in actions]


def to_speaking(d: Driver) -> None:
    d.frames(True, 500)
    d.frames(False, 500)
    assert d.sm.state is State.THINKING
    assert kinds(d.call("on_transcript", "what is the weather")) == [SendToBrain]
    d.call("on_playback_started")
    assert d.sm.state is State.SPEAKING


def test_utterance_start_and_endpoint():
    d = Driver(min_speech_ms=120, endpoint_ms=450)
    assert d.frames(True, 110) == []
    acts = d.frames(True, 20)
    assert kinds(acts) == [UtteranceStarted]
    assert acts[0].start_time == pytest.approx(0.01)
    assert d.sm.state is State.USER_SPEAKING
    d.frames(True, 300)
    last_speech = d.t
    assert d.frames(False, 440) == []
    acts = d.frames(False, 10)
    assert kinds(acts) == [UtteranceEnded]
    assert acts[0].speech_end == pytest.approx(last_speech)
    assert d.sm.state is State.THINKING


def test_short_noise_burst_ignored_while_listening():
    d = Driver(min_speech_ms=120)
    for _ in range(10):
        d.frames(True, 60)
        d.frames(False, 60)
    assert d.sm.state is State.LISTENING
    assert d.actions == []


def test_brief_dip_does_not_end_utterance():
    d = Driver(endpoint_ms=450, min_speech_ms=120)
    d.frames(True, 200)
    d.frames(False, 300)
    d.frames(True, 200)
    assert d.sm.state is State.USER_SPEAKING


def test_barge_in_after_threshold_and_grace():
    d = Driver(barge_in_ms=300, barge_in_grace_ms=1000)
    to_speaking(d)
    d.frames(False, 1000)  # grace passes
    assert d.frames(True, 290) == []
    acts = d.frames(True, 10)
    assert kinds(acts) == [PausePlayback, UtteranceStarted]  # phase 1: pause, do not interrupt yet
    assert acts[1].start_time == pytest.approx(d.t - 0.29)
    assert d.sm.state is State.BARGE_CHECK


def test_barge_in_ignored_during_grace_period():
    d = Driver(barge_in_ms=300, barge_in_grace_ms=1000)
    to_speaking(d)
    d.frames(True, 900)  # echo/self-speech at the start of the reply
    assert d.sm.state is State.SPEAKING
    assert StopPlayback not in kinds(d.actions)


def test_speech_spanning_grace_end_needs_full_threshold_run():
    d = Driver(barge_in_ms=300, barge_in_grace_ms=1000)
    to_speaking(d)
    d.frames(False, 800)
    d.frames(True, 250)  # 50 ms past the grace end, but speech run is 250 ms
    assert d.sm.state is State.SPEAKING
    d.frames(True, 50)
    assert d.sm.state is State.BARGE_CHECK


def test_noise_below_threshold_ignored_during_playback():
    d = Driver(barge_in_ms=300, barge_in_grace_ms=0)
    to_speaking(d)
    for _ in range(20):
        d.frames(True, 200)
        d.frames(False, 50)
    assert d.sm.state is State.SPEAKING


def test_interrupt_then_drain_then_resend_sequencing():
    d = Driver(barge_in_ms=300, barge_in_grace_ms=0, endpoint_ms=450)
    to_speaking(d)
    d.frames(True, 300)
    assert d.sm.state is State.BARGE_CHECK
    d.frames(True, 400)
    acts = d.frames(False, 600)
    assert kinds(acts) == [UtteranceEnded] and acts[0].tentative
    assert InterruptBrain not in kinds(d.actions), "brain must not be interrupted before the transcript"
    acts = d.call("on_transcript", "no, tell me about tomorrow")
    assert kinds(acts) == [StopPlayback, InterruptBrain]
    assert d.sm.state is State.INTERRUPTING
    acts = d.call("on_drain_complete")
    assert kinds(acts) == [SendToBrain] and acts[0].text == "no, tell me about tomorrow"
    assert d.sm.state is State.THINKING


@pytest.mark.parametrize("filler", ["and?", "okay", "So?", "Man.", "", "Sales"])
def test_filler_barge_in_resumes_playback_without_interrupting(filler):
    d = Driver(barge_in_ms=300, barge_in_grace_ms=0, endpoint_ms=450)
    to_speaking(d)
    d.frames(True, 350)
    d.frames(False, 500)
    acts = d.call("on_transcript", filler)
    assert kinds(acts) == [UtteranceDiscarded, ResumePlayback]
    assert d.sm.state is State.SPEAKING
    assert InterruptBrain not in kinds(d.actions) and StopPlayback not in kinds(d.actions)
    assert SendToBrain not in kinds(d.actions[-2:])
    d.call("on_reply_finished")
    assert d.sm.state is State.LISTENING


def test_filler_during_thinking_tool_use_does_not_interrupt():
    d = Driver(barge_in_ms=300, endpoint_ms=450)
    d.frames(True, 400)
    d.frames(False, 500)
    assert kinds(d.call("on_transcript", "list the files")) == [SendToBrain]
    d.frames(True, 300)  # "and?" while a tool runs
    assert d.sm.state is State.BARGE_CHECK
    d.frames(False, 500)
    acts = d.call("on_transcript", "And?")
    assert kinds(acts) == [UtteranceDiscarded, ResumePlayback]
    assert d.sm.state is State.THINKING
    assert InterruptBrain not in kinds(d.actions)


def test_reply_finishing_during_barge_check_then_filler_returns_to_listening():
    d = Driver(barge_in_ms=300, endpoint_ms=450)
    d.frames(True, 400)
    d.frames(False, 500)
    d.call("on_transcript", "list the files")
    d.frames(True, 300)
    assert d.call("on_reply_finished") == []
    d.frames(False, 500)
    d.call("on_transcript", "okay")
    assert d.sm.state is State.LISTENING


def test_reply_finishing_during_barge_check_then_real_request_sends():
    d = Driver(barge_in_ms=300, endpoint_ms=450)
    d.frames(True, 400)
    d.frames(False, 500)
    d.call("on_transcript", "list the files")
    d.frames(True, 300)
    d.call("on_reply_finished")
    d.frames(False, 500)
    assert kinds(d.call("on_transcript", "stop, list the files")) == [StopPlayback, InterruptBrain]
    assert kinds(d.call("on_drain_complete")) == [SendToBrain]


def test_playback_starting_during_barge_check_resumes_into_speaking():
    d = Driver(barge_in_ms=300, endpoint_ms=450, barge_in_grace_ms=0)
    d.frames(True, 400)
    d.frames(False, 500)
    d.call("on_transcript", "list the files")
    d.frames(True, 300)
    d.call("on_playback_started")
    d.frames(False, 500)
    d.call("on_transcript", "uh")
    assert d.sm.state is State.SPEAKING


def test_end_phrase_during_barge_check_ends_session():
    d = Driver(barge_in_ms=300, barge_in_grace_ms=0, endpoint_ms=450)
    to_speaking(d)
    d.frames(True, 350)
    d.frames(False, 500)
    acts = d.call("on_transcript", "goodbye")
    assert kinds(acts) == [StopPlayback, InterruptBrain, EndSession]


def test_no_audio_captured_after_barge_check_endpoint():
    d = Driver(barge_in_ms=300, barge_in_grace_ms=0, endpoint_ms=450)
    to_speaking(d)
    d.frames(True, 350)
    assert d.sm.capturing
    d.frames(False, 500)
    assert not d.sm.capturing


def test_barge_in_while_thinking():
    d = Driver(barge_in_ms=300)
    d.frames(True, 300)
    d.frames(False, 500)
    d.call("on_transcript", "hello there")
    assert d.sm.state is State.THINKING
    acts = d.frames(True, 300)
    assert kinds(acts) == [PausePlayback, UtteranceStarted]


def test_reply_finished_returns_to_listening():
    d = Driver()
    to_speaking(d)
    d.call("on_reply_finished")
    assert d.sm.state is State.LISTENING


def test_empty_transcript_discarded():
    d = Driver()
    d.frames(True, 300)
    d.frames(False, 500)
    assert kinds(d.call("on_transcript", "  ...  ")) == [UtteranceDiscarded]
    assert d.sm.state is State.LISTENING


@pytest.mark.parametrize("text", ["Goodbye.", "Good bye.", "Good-bye!", "ok goodbye", "End talk!", "please stop talking", "Goodbye Claude"])
def test_end_phrase_ends_session(text):
    d = Driver()
    d.frames(True, 300)
    d.frames(False, 500)
    acts = d.call("on_transcript", text)
    assert kinds(acts) == [EndSession] and acts[0].reason == "end_phrase"
    assert d.sm.state is State.IDLE


@pytest.mark.parametrize("text", ["say goodbye to the old parser in this file please", "stop", "talking points", ""])
def test_not_end_phrase(text):
    assert not is_end_phrase(text, ("end talk", "stop talking", "goodbye"))


def test_custom_end_phrase():
    assert is_end_phrase("That's all, folks", ("that's all folks",))


def test_silence_timeout():
    d = Driver(silence_timeout_s=2.0)
    d.frames(False, 1990)
    assert d.sm.state is State.LISTENING
    acts = d.frames(False, 10)
    assert kinds(acts) == [EndSession] and acts[0].reason == "silence"
    assert d.frames(True, 500) == []  # idle ignores frames


def test_silence_timeout_resets_after_activity():
    d = Driver(silence_timeout_s=2.0)
    d.frames(False, 1500)
    d.frames(True, 300)
    d.frames(False, 500)
    d.call("on_transcript", "hi there")
    d.call("on_reply_finished")
    d.frames(False, 1900)
    assert d.sm.state is State.LISTENING


def test_silence_timeout_zero_never_fires():
    d = Driver(silence_timeout_s=0)
    d.frames(False, 10_000)
    assert d.sm.state is State.LISTENING


def test_max_utterance_forces_endpoint():
    d = Driver(max_utterance_s=1.0)
    d.frames(True, 1200)
    assert d.sm.state is State.THINKING


def test_stop_from_speaking_interrupts():
    d = Driver()
    to_speaking(d)
    acts = d.call("stop")
    assert kinds(acts) == [StopPlayback, InterruptBrain, EndSession]


def test_push_to_talk_mode():
    d = Driver(hands_free=False)
    d.frames(True, 1000)
    assert d.sm.state is State.LISTENING
    assert kinds(d.call("on_ptt", True)) == [UtteranceStarted]
    d.frames(False, 2000)  # silence does not end a held utterance
    assert d.sm.state is State.USER_SPEAKING
    assert kinds(d.call("on_ptt", False)) == [UtteranceEnded]
    d.call("on_transcript", "hello there")
    d.call("on_playback_started")
    d.frames(True, 2000)  # no VAD barge-in in PTT mode
    assert d.sm.state is State.SPEAKING
    assert kinds(d.call("on_ptt", True)) == [StopPlayback, InterruptBrain, UtteranceStarted]
    d.call("on_drain_complete")
    assert kinds(d.call("on_ptt", False)) == [UtteranceEnded]


def test_submit_text():
    d = Driver()
    assert kinds(d.call("submit_text", "hi there")) == [SendToBrain]
    d.call("on_reply_finished")
    assert kinds(d.call("submit_text", "goodbye")) == [EndSession]


def test_history_records_transitions():
    d = Driver()
    to_speaking(d)
    states = [s for _, s in d.sm.history]
    assert states == [State.LISTENING, State.USER_SPEAKING, State.THINKING, State.SPEAKING]


# ---- transcript gate ---------------------------------------------------------
END = ("end talk", "stop talking", "goodbye")
JUNK = ["", "   ", "...", "?", "and", "And?", "so?", "So.", "okay", "Okay.", "OK!", "ok", "um", "Uh.", "like",
        "yeah", "Yes.", "yep", "hmm", "Huh?", "ah", "Oh.", "Man.", "Ready.", "Sending", "Sales", "um, so",
        "okay so", "and, uh", "Yeah okay.", "hello", "files", "And you", "And you?", "Thank you.",
        "Okay then.", "So you", "Yeah, that's good."]


@pytest.mark.parametrize("text", JUNK)
def test_gate_rejects_junk(text):
    assert gate_transcript(text, END) is not None


@pytest.mark.parametrize("text", ["Is a project available", "list the files", "List the files.",
                                  "stop, list the files", "what is this repo", "What's in main.py?",
                                  "Is a project available... list the files."])
def test_gate_accepts_real_requests(text):
    assert gate_transcript(text, END) is None


@pytest.mark.parametrize("text", ["goodbye", "Goodbye.", "end talk"])
def test_gate_always_accepts_end_phrases(text):
    assert gate_transcript(text, END) is None


def test_gate_reasons():
    assert gate_transcript("and?", END) == "filler"
    assert gate_transcript("  ", END) == "empty"
    assert gate_transcript("hello", END) == "too_short"


def test_filler_after_listening_is_discarded_not_sent():
    d = Driver()
    d.frames(True, 400)
    d.frames(False, 500)
    acts = d.call("on_transcript", "Okay.")
    assert kinds(acts) == [UtteranceDiscarded] and acts[0].reason == "filler"
    assert d.sm.state is State.LISTENING


def test_typed_text_bypasses_gate():
    d = Driver()
    assert kinds(d.call("submit_text", "status?")) == [SendToBrain]


def test_default_min_speech_is_at_least_300ms():
    assert TurnConfig().min_speech_ms >= 300
    d = Driver()
    d.frames(True, 250)  # a short click/breath does not open an utterance
    assert d.sm.state is State.LISTENING


def test_onset_includes_short_word_before_a_brief_pause():
    # "Stop," (250 ms) + 150 ms comma pause + "list the files": the run that reaches min_speech starts
    # at "list", but the utterance must start at "Stop"
    d = Driver(min_speech_ms=450)
    d.frames(False, 500)
    t_stop = d.t + 0.01
    d.frames(True, 250)
    d.frames(False, 150)
    acts = d.frames(True, 450)
    assert kinds(acts) == [UtteranceStarted]
    assert acts[0].start_time == pytest.approx(t_stop)


def test_onset_ignores_speech_before_a_long_gap():
    d = Driver(min_speech_ms=450)
    d.frames(True, 100)  # a click
    d.frames(False, 600)
    t0 = d.t + 0.01
    acts = d.frames(True, 450)
    assert acts[0].start_time == pytest.approx(t0)


def test_default_endpoint_keeps_a_natural_half_second_pause_in_one_turn():
    assert TurnConfig().endpoint_ms >= 600
    d = Driver(endpoint_ms=TurnConfig().endpoint_ms)
    d.frames(True, 1200)  # "Is a project available,"
    d.frames(False, 500)  # natural pause
    d.frames(True, 800)  # "list the files."
    assert UtteranceEnded not in kinds(d.actions)
    d.frames(False, 600)
    assert kinds(d.actions) == [UtteranceStarted, UtteranceEnded]


@pytest.mark.parametrize("text,ok", [("stop, list the files", True), ("Stop it now please", True),
                                     ("wait, stop", True), ("list files", False), ("list the files", True),
                                     ("no, the other one", True), ("tell me", False)])
def test_barge_gate_is_stricter(text, ok):
    assert (gate_transcript(text, END, barge=True) is None) is ok


def test_two_word_junk_during_tool_use_does_not_interrupt():
    d = Driver(barge_in_ms=300, endpoint_ms=450)
    d.frames(True, 400)
    d.frames(False, 500)
    d.call("on_transcript", "list the files")
    d.frames(True, 400)
    d.frames(False, 500)
    acts = d.call("on_transcript", "And you")  # what STT made of "and?" in the real-pipeline sim
    assert kinds(acts) == [UtteranceDiscarded, ResumePlayback]
    assert InterruptBrain not in kinds(d.actions)


def test_speech_during_thinking_before_transcript_does_not_barge_in():
    # P1 regression: STT for utterance N is still running; a filler must not supersede N
    d = Driver(barge_in_ms=300, endpoint_ms=450)
    d.frames(True, 400)
    d.frames(False, 500)
    assert d.sm.state is State.THINKING
    acts = d.frames(True, 400)  # "okay" while N is still being transcribed
    d.frames(False, 500)
    assert acts == [] and d.sm.state is State.THINKING
    acts = d.call("on_transcript", "list the files")
    assert acts == [SendToBrain("list the files")]
    assert PausePlayback not in kinds(d.actions) and InterruptBrain not in kinds(d.actions)


def test_filler_during_thinking_after_send_pauses_resumes_without_interrupt():
    d = Driver(barge_in_ms=300, endpoint_ms=450)
    d.frames(True, 400)
    d.frames(False, 500)
    assert kinds(d.call("on_transcript", "list the files")) == [SendToBrain]
    assert kinds(d.frames(True, 300)) == [PausePlayback, UtteranceStarted]
    d.frames(False, 500)
    assert kinds(d.call("on_transcript", "okay")) == [UtteranceDiscarded, ResumePlayback]
    assert d.sm.state is State.THINKING
    assert InterruptBrain not in kinds(d.actions) and StopPlayback not in kinds(d.actions)
