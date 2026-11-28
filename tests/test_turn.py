from __future__ import annotations

import pytest

from claude_code_voice_assistant.turn import (
    EndSession,
    InterruptBrain,
    SendToBrain,
    State,
    StopPlayback,
    TurnConfig,
    TurnStateMachine,
    UtteranceDiscarded,
    UtteranceEnded,
    UtteranceStarted,
    is_end_phrase,
)


class Driver:
    """Feeds 10 ms frames with a deterministic clock."""

    def __init__(self, **cfg):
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
    d = Driver(endpoint_ms=450)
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
    assert kinds(acts) == [StopPlayback, InterruptBrain, UtteranceStarted]
    assert acts[2].start_time == pytest.approx(d.t - 0.29)
    assert d.sm.state is State.INTERRUPTING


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
    assert d.sm.state is State.INTERRUPTING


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
    assert d.sm.state is State.INTERRUPTING
    after = len(d.actions)
    d.frames(True, 400)
    d.frames(False, 600)  # user finished before the brain drained
    assert UtteranceEnded not in kinds(d.actions[after:]), "must not release utterance before drain"
    acts = d.call("on_drain_complete")
    assert kinds(acts) == [UtteranceEnded]
    assert d.sm.state is State.THINKING
    assert kinds(d.call("on_transcript", "no, tell me about tomorrow")) == [SendToBrain]


def test_drain_completes_while_user_still_talking():
    d = Driver(barge_in_ms=300, barge_in_grace_ms=0, endpoint_ms=450)
    to_speaking(d)
    d.frames(True, 300)
    assert d.call("on_drain_complete") == []
    assert d.sm.state is State.USER_SPEAKING
    d.frames(True, 200)
    acts = d.frames(False, 450)
    assert kinds(acts) == [UtteranceEnded]


def test_user_resumes_during_drain_cancels_pending_end():
    d = Driver(barge_in_ms=300, barge_in_grace_ms=0, endpoint_ms=450)
    to_speaking(d)
    d.frames(True, 300)
    d.frames(False, 500)
    d.frames(True, 100)
    d.call("on_drain_complete")
    assert d.sm.state is State.USER_SPEAKING


def test_barge_in_while_thinking():
    d = Driver(barge_in_ms=300)
    d.frames(True, 300)
    d.frames(False, 500)
    d.call("on_transcript", "hello")
    assert d.sm.state is State.THINKING
    acts = d.frames(True, 300)
    assert kinds(acts) == [StopPlayback, InterruptBrain, UtteranceStarted]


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


@pytest.mark.parametrize("text", ["Goodbye.", "ok goodbye", "End talk!", "please stop talking", "Goodbye Claude"])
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
    d.call("on_transcript", "hi")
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
    d.call("on_transcript", "hello")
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
