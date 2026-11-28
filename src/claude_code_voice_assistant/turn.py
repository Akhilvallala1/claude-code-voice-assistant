"""Pure, deterministic turn-taking / barge-in state machine.

No audio, no threads, no wall clock: it is driven by explicit events that carry
a timestamp (seconds, any monotonic origin) and returns a list of actions that
the session runtime executes. This makes every timing rule unit-testable.

States::

    IDLE -> start() -> LISTENING
    LISTENING --(speech >= min_speech_ms)--> USER_SPEAKING        [UtteranceStarted]
    LISTENING --(no activity >= silence_timeout)--> IDLE          [EndSession("silence")]
    USER_SPEAKING --(silence >= endpoint_ms)--> THINKING          [UtteranceEnded]
    THINKING --transcript(empty)--> LISTENING
    THINKING --transcript(end phrase)--> IDLE                     [EndSession("end_phrase")]
    THINKING --transcript(text)--> THINKING                       [SendToBrain]
    THINKING --playback_started--> SPEAKING
    SPEAKING/THINKING --reply_finished--> LISTENING
    SPEAKING --(after grace, speech >= barge_in_ms)--> INTERRUPTING
                                     [StopPlayback, InterruptBrain, UtteranceStarted]
    INTERRUPTING --drain_complete & user endpoint--> THINKING     [UtteranceEnded]
    INTERRUPTING --drain_complete & still talking--> USER_SPEAKING

Sequencing guarantee: after a barge-in the new utterance is only released
(UtteranceEnded) once the brain has been drained, so the runtime never sends a
new query while the previous response is still streaming.
"""

from __future__ import annotations

import enum
import re
import string
from dataclasses import dataclass, field


class State(enum.Enum):
    IDLE = "idle"
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTING = "interrupting"


# ---- actions -----------------------------------------------------------
@dataclass(frozen=True)
class Action:
    pass


@dataclass(frozen=True)
class UtteranceStarted(Action):
    start_time: float  # when speech actually began (includes the detection run)


@dataclass(frozen=True)
class UtteranceEnded(Action):
    speech_end: float  # time of the last speech frame (VAD endpoint reference)


@dataclass(frozen=True)
class UtteranceDiscarded(Action):
    reason: str


@dataclass(frozen=True)
class SendToBrain(Action):
    text: str


@dataclass(frozen=True)
class StopPlayback(Action):
    pass


@dataclass(frozen=True)
class InterruptBrain(Action):
    pass


@dataclass(frozen=True)
class EndSession(Action):
    reason: str  # "end_phrase" | "silence" | "user"


@dataclass
class TurnConfig:
    frame_ms: float = 10.0
    min_speech_ms: float = 120.0  # sustained speech to start an utterance while listening
    endpoint_ms: float = 350.0  # trailing silence that ends an utterance
    barge_in_ms: float = 300.0  # sustained speech during playback to interrupt
    barge_in_grace_ms: float = 1000.0  # ignore barge-in in the first part of each reply
    silence_timeout_s: float = 300.0  # end session after this long with no activity (0 = never)
    max_utterance_s: float = 30.0
    barge_in_while_thinking: bool = True
    hands_free: bool = True  # False = push-to-talk: VAD never opens an utterance
    end_phrases: tuple[str, ...] = ("end talk", "stop talking", "goodbye")


_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().translate(_PUNCT)).strip()


def is_end_phrase(text: str, phrases: tuple[str, ...] | list[str], max_extra_words: int = 2) -> bool:
    """True if the utterance is (essentially) one of the end phrases.

    Matches the phrase exactly, or the phrase with up to ``max_extra_words``
    leading/trailing filler words ("ok goodbye", "goodbye claude"), so that a
    long sentence that merely contains "goodbye" does not end the session.
    """
    t = normalize_phrase(text)
    if not t:
        return False
    words = t.split()
    for p in phrases:
        pn = normalize_phrase(p)
        if not pn:
            continue
        pw = pn.split()
        if t == pn:
            return True
        if len(words) <= len(pw) + max_extra_words:
            for i in range(len(words) - len(pw) + 1):
                if words[i : i + len(pw)] == pw:
                    return True
    return False


@dataclass
class TurnStateMachine:
    cfg: TurnConfig = field(default_factory=TurnConfig)
    state: State = State.IDLE
    _speech_run_ms: float = 0.0
    _silence_run_ms: float = 0.0
    _last_speech_t: float | None = None
    _utt_start_t: float | None = None
    _last_activity_t: float = 0.0
    _reply_audio_t: float | None = None
    _drained: bool = True
    _pending_end: float | None = None  # user endpoint reached while still draining
    _ptt_down: bool = False
    history: list[tuple[float, State]] = field(default_factory=list)

    @property
    def capturing(self) -> bool:
        """True while the user's current utterance is still open (audio belongs to it)."""
        if self.state is State.USER_SPEAKING:
            return True
        return self.state is State.INTERRUPTING and self._pending_end is None

    # ------------------------------------------------------------------ util
    def _go(self, s: State, now: float) -> None:
        if s is not self.state:
            self.state = s
            self.history.append((now, s))

    def _reset_runs(self) -> None:
        self._speech_run_ms = 0.0
        self._silence_run_ms = 0.0

    # ---------------------------------------------------------------- events
    def start(self, now: float) -> list[Action]:
        self._last_activity_t = now
        self._reset_runs()
        self._go(State.LISTENING, now)
        return []

    def stop(self, now: float, reason: str = "user") -> list[Action]:
        acts: list[Action] = []
        if self.state in (State.SPEAKING, State.THINKING, State.INTERRUPTING):
            acts += [StopPlayback(), InterruptBrain()]
        self._go(State.IDLE, now)
        acts.append(EndSession(reason))
        return acts

    def on_frame(self, is_speech: bool, now: float) -> list[Action]:
        """Feed one VAD decision for one audio frame of ``cfg.frame_ms``."""
        if self.state is State.IDLE:
            return []
        fm = self.cfg.frame_ms
        if is_speech:
            self._speech_run_ms += fm
            self._silence_run_ms = 0.0
            self._last_speech_t = now
        else:
            self._silence_run_ms += fm
            # short dips do not fully reset a speech run (hysteresis)
            if self._silence_run_ms >= 3 * fm:
                self._speech_run_ms = 0.0

        st = self.state
        if self._ptt_down:
            return []
        if not self.cfg.hands_free and st is not State.INTERRUPTING:
            to = self.cfg.silence_timeout_s
            if st is State.LISTENING and to > 0 and now - self._last_activity_t >= to:
                self._go(State.IDLE, now)
                return [EndSession("silence")]
            return []
        if st is State.LISTENING:
            if self._speech_run_ms >= self.cfg.min_speech_ms:
                return self._begin_utterance(now)
            to = self.cfg.silence_timeout_s
            if to > 0 and now - self._last_activity_t >= to:
                self._go(State.IDLE, now)
                return [EndSession("silence")]
            return []
        if st is State.USER_SPEAKING:
            return self._track_utterance(now)
        if st is State.SPEAKING:
            if self._reply_audio_t is not None and (now - self._reply_audio_t) * 1000.0 < self.cfg.barge_in_grace_ms:
                return []
            if self._speech_run_ms >= self.cfg.barge_in_ms:
                return self._barge_in(now)
            return []
        if st is State.THINKING:
            if self.cfg.barge_in_while_thinking and self._speech_run_ms >= self.cfg.barge_in_ms:
                return self._barge_in(now)
            return []
        if st is State.INTERRUPTING:
            if self._pending_end is None:
                if self._silence_run_ms >= self.cfg.endpoint_ms and self._last_speech_t is not None:
                    self._pending_end = self._last_speech_t
            elif is_speech:
                self._pending_end = None  # user resumed talking
            return []
        return []

    def _begin_utterance(self, now: float) -> list[Action]:
        start = now - self._speech_run_ms / 1000.0 + self.cfg.frame_ms / 1000.0
        self._utt_start_t = start
        self._last_activity_t = now
        self._silence_run_ms = 0.0
        self._go(State.USER_SPEAKING, now)
        return [UtteranceStarted(start)]

    def _track_utterance(self, now: float) -> list[Action]:
        self._last_activity_t = now
        if self._silence_run_ms >= self.cfg.endpoint_ms:
            return self._end_utterance(now)
        if self._utt_start_t is not None and now - self._utt_start_t >= self.cfg.max_utterance_s:
            return self._end_utterance(now)
        return []

    def _end_utterance(self, now: float) -> list[Action]:
        end = self._last_speech_t if self._last_speech_t is not None else now
        self._reset_runs()
        self._utt_start_t = None
        self._go(State.THINKING, now)
        return [UtteranceEnded(end)]

    def _barge_in(self, now: float) -> list[Action]:
        start = now - self._speech_run_ms / 1000.0 + self.cfg.frame_ms / 1000.0
        self._utt_start_t = start
        self._pending_end = None
        self._drained = False
        self._last_activity_t = now
        self._silence_run_ms = 0.0
        self._go(State.INTERRUPTING, now)
        return [StopPlayback(), InterruptBrain(), UtteranceStarted(start)]

    # -- runtime callbacks -------------------------------------------------
    def submit_text(self, text: str, now: float) -> list[Action]:
        """Typed input (--text mode): behaves like a finished utterance with this transcript."""
        if self.state is State.IDLE:
            return []
        self._go(State.THINKING, now)
        return self.on_transcript(text, now)

    def on_transcript(self, text: str, now: float) -> list[Action]:
        """Result of STT for the utterance released by UtteranceEnded."""
        self._last_activity_t = now
        if self.state is not State.THINKING:
            return []
        t = text.strip()
        if not t or not any(c.isalnum() for c in t):
            self._go(State.LISTENING, now)
            self._reset_runs()
            return [UtteranceDiscarded("empty")]
        if is_end_phrase(t, self.cfg.end_phrases):
            self._go(State.IDLE, now)
            return [EndSession("end_phrase")]
        self._reply_audio_t = None
        return [SendToBrain(t)]

    def on_playback_started(self, now: float) -> list[Action]:
        if self.state is State.THINKING:
            self._reply_audio_t = now
            self._reset_runs()
            self._go(State.SPEAKING, now)
        return []

    def on_reply_finished(self, now: float) -> list[Action]:
        """Brain finished the turn and all queued audio has played out."""
        self._last_activity_t = now
        if self.state in (State.SPEAKING, State.THINKING):
            self._reply_audio_t = None
            self._reset_runs()
            self._go(State.LISTENING, now)
        return []

    def on_drain_complete(self, now: float) -> list[Action]:
        """The interrupted brain turn has reached its ResultMessage."""
        self._drained = True
        if self.state is not State.INTERRUPTING:
            return []
        if self._pending_end is not None:
            end = self._pending_end
            self._pending_end = None
            self._reset_runs()
            self._utt_start_t = None
            self._go(State.THINKING, now)
            return [UtteranceEnded(end)]
        self._go(State.USER_SPEAKING, now)
        return self._track_utterance(now)

    # -- push to talk ------------------------------------------------------
    def on_ptt(self, pressed: bool, now: float) -> list[Action]:
        """Push-to-talk toggle/hold. Press starts an utterance (barging in if needed)."""
        self._last_activity_t = now
        if pressed and not self._ptt_down:
            self._ptt_down = True
            if self.state in (State.SPEAKING, State.THINKING):
                acts = self._barge_in(now)
                return acts
            if self.state is State.LISTENING:
                self._utt_start_t = now
                self._go(State.USER_SPEAKING, now)
                return [UtteranceStarted(now)]
            return []
        if not pressed and self._ptt_down:
            self._ptt_down = False
            if self.state is State.USER_SPEAKING:
                self._last_speech_t = now
                return self._end_utterance(now)
            if self.state is State.INTERRUPTING:
                self._pending_end = now
                if self._drained:
                    return self.on_drain_complete(now)
        return []
