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
    SPEAKING/THINKING --(after grace, speech >= barge_in_ms)--> BARGE_CHECK
                                     [PausePlayback, UtteranceStarted]       (phase 1)
    BARGE_CHECK --(silence >= endpoint_ms)--> BARGE_CHECK  [UtteranceEnded(tentative)]
    BARGE_CHECK --transcript rejected--> previous state   [UtteranceDiscarded, ResumePlayback]
    BARGE_CHECK --transcript accepted--> INTERRUPTING      [StopPlayback, InterruptBrain] (phase 2)
    INTERRUPTING --drain_complete (accepted text)--> THINKING  [SendToBrain]
    (push-to-talk barge-in still interrupts immediately)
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
from collections.abc import Callable
from dataclasses import dataclass, field


class State(enum.Enum):
    IDLE = "idle"
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTING = "interrupting"
    BARGE_CHECK = "barge_check"  # playback paused, checking the user's words before interrupting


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
    tentative: bool = False  # barge-in candidate: the transcript decides whether to interrupt


@dataclass(frozen=True)
class UtteranceDiscarded(Action):
    reason: str
    tentative: bool = False


@dataclass(frozen=True)
class SendToBrain(Action):
    text: str
    onset: float | None = None  # R3-08: speech onset of THIS utterance (answer timing checks)


@dataclass(frozen=True)
class StopPlayback(Action):
    pass


@dataclass(frozen=True)
class InterruptBrain(Action):
    # False: the barge-in text must not be merged with the request being interrupted
    # (cancel intent, or a correction that starts with an interrupt word)
    carry_ok: bool = True


@dataclass(frozen=True)
class Cancelled(Action):
    """The user said "stop"/"cancel"/...: the reply was interrupted and nothing is sent."""
    text: str


@dataclass(frozen=True)
class PausePlayback(Action):
    """Phase 1 of a barge-in: hold playback (keep the queue) while the user's words are checked."""


@dataclass(frozen=True)
class ResumePlayback(Action):
    """The barge-in candidate was rejected (filler/noise): continue the reply as if nothing happened."""


@dataclass(frozen=True)
class EndSession(Action):
    reason: str  # "end_phrase" | "silence" | "user"


@dataclass
class TurnConfig:
    frame_ms: float = 10.0
    min_speech_ms: float = 300.0  # sustained speech to start an utterance while listening
    endpoint_ms: float = 600.0  # trailing silence that ends an utterance (mid-sentence pauses are ~0.3-0.5 s)
    barge_in_ms: float = 300.0  # sustained speech during playback to interrupt
    barge_in_grace_ms: float = 1000.0  # ignore barge-in in the first part of each reply
    silence_timeout_s: float = 300.0  # end session after this long with no activity (0 = never)
    max_utterance_s: float = 30.0
    barge_in_while_thinking: bool = True
    hands_free: bool = True  # False = push-to-talk: VAD never opens an utterance
    end_phrases: tuple[str, ...] = ("end talk", "stop talking", "goodbye")
    min_words: int = 2  # transcript gate: fewer words than this is not a turn
    onset_gap_ms: float = 300.0  # speech separated by less than this belongs to the same words
    max_onset_lookback_s: float = 1.5
    # no echo cancellation: hands-free barge-in must start with an interrupt word ("stop, ...")
    barge_requires_interrupt_word: bool = False
    # after playout ends, ignore speech onsets for this long (device output latency + room tail)
    post_playout_holdoff_ms: float = 300.0


# Words that alone never make a turn (STT junk on breaths/noise, back-channel sounds).
FILLER_WORDS = frozenset({
    "and", "so", "okay", "ok", "um", "umm", "uh", "uhh", "uhm", "er", "like", "yeah", "yes", "yep", "yup",
    "hmm", "hm", "mm", "mhm", "huh", "ah", "oh", "man", "ready", "sending", "sales", "well", "right",
    "alright", "hey", "the", "a", "an", "i", "it", "but", "or",
})
# Words that carry no request on their own; a transcript made only of these and fillers is junk
# ("And you", "Thank you", "Okay then": typical STT output for a breath, a cough or "and?").
WEAK_WORDS = frozenset({
    "you", "me", "too", "then", "now", "thanks", "thank", "that", "this", "there", "sure", "good", "great",
    "cool", "nice", "wow", "really", "bye", "thats", "its", "is",
})
# A barge-in (Claude is working or talking) needs 3+ words, or 2+ starting with one of these.
INTERRUPT_WORDS = frozenset({"stop", "wait", "cancel", "no", "actually", "hold", "pause", "nevermind", "never",
                             "enough", "quiet", "shush", "halt"})
# Cancel intent: a short barge-in that starts with one of these interrupts WITHOUT sending anything.
CANCEL_STARTS = ("stop", "cancel", "wait", "no", "never mind", "nevermind", "hold on", "hold it", "pause",
                 "halt", "enough", "quiet", "shush", "be quiet", "forget it")
CANCEL_MAX_WORDS = 4


def _words(text: str) -> list[str]:
    return normalize_phrase(text.replace("'", "").replace("\u2019", "")).split()


def starts_with_interrupt_word(text: str) -> bool:
    w = _words(text)
    return bool(w) and (w[0] in INTERRUPT_WORDS or " ".join(w[:2]) in ("never mind", "hold on"))


# R3-13: words that still mean "interrupt" when they are not the first word (no "no"/"actually")
_EARLY_INTERRUPT = frozenset({"stop", "wait", "cancel", "pause", "halt", "enough", "quiet", "shush"})


def interrupt_word_index(text: str, max_words: int = 5) -> int | None:
    """Index of an interrupt word among the first ``max_words`` words ("...found one stop just
    tell me" -> 3), or None. Position 0 accepts every interrupt word."""
    w = _words(text)
    if starts_with_interrupt_word(text):
        return 0
    for i, x in enumerate(w[:max_words]):
        if x in _EARLY_INTERRUPT or " ".join(w[i:i + 2]) in ("never mind", "hold on"):
            return i
    return None


def strip_before_interrupt_word(text: str, max_words: int = 5) -> str:
    """Drop an echo prefix before an early interrupt word (keeps the original spelling)."""
    i = interrupt_word_index(text, max_words)
    if not i:
        return text
    toks = text.split()
    seen = 0
    for j, tok in enumerate(toks):
        if _words(tok):
            if seen == i:
                return " ".join(toks[j:])
            seen += len(_words(tok))
    return text


def is_cancel_intent(text: str) -> bool:
    """"Stop." / "Cancel that" / "No wait" / "Never mind" / "Hold on": a short utterance that only
    asks Claude to stop. Longer ones ("stop, just tell me how many files") are a new request."""
    w = _words(text)
    if not w or len(w) > CANCEL_MAX_WORDS:
        return False
    j = " ".join(w)
    if not any(j == c or j.startswith(c + " ") for c in CANCEL_STARTS):
        return False
    rest = j
    for c in sorted(CANCEL_STARTS, key=len, reverse=True):
        if rest.startswith(c):
            rest = rest[len(c):].strip()
            break
    filler = {"it", "that", "this", "please", "now", "stop", "wait", "no", "cancel", "talking", "a", "sec",
              "second", "moment", "minute", "on", "the", "there", "ok", "okay", "thanks", "thank", "you", "just",
              "dont", "do", "mind", "never", "hold", "right"}
    return all(x in filler for x in rest.split())


def gate_transcript(text: str, end_phrases: tuple[str, ...] | list[str] = (), min_words: int = 2,
                    barge: bool = False, barge_min_words: int = 3,
                    require_interrupt_word: bool = False) -> str | None:
    """Decide whether an STT transcript is a real turn.

    Returns ``None`` if accepted, otherwise a short rejection reason. Rejects empty,
    punctuation-only and filler-only transcripts ("and?", "okay.", "um so", "and you") and
    anything with fewer than ``min_words`` words. With ``barge=True`` (the transcript would
    interrupt Claude) it needs ``barge_min_words`` words unless it starts with an interrupt
    word ("stop, list the files"). End phrases ("goodbye") are always accepted.
    """
    t = normalize_phrase(text.replace("'", "").replace("\u2019", ""))
    if not t or not any(c.isalnum() for c in t):
        return "empty"
    if end_phrases and is_end_phrase(text, end_phrases):
        return None
    words = t.split()
    if barge and is_cancel_intent(text):
        return None  # one-word "Stop." must work while Claude is thinking or talking
    if all(w in FILLER_WORDS or w in WEAK_WORDS for w in words):
        return "filler"
    if barge and require_interrupt_word and not starts_with_interrupt_word(text):
        return "no_interrupt_word"
    if len(words) < min_words:
        return "too_short"
    if barge and len(words) < barge_min_words and words[0] not in INTERRUPT_WORDS:
        return "too_short_for_barge_in"
    return None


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
    t = re.sub(r"\bgood bye\b", "goodbye", t)  # STT often writes "Good bye." / "Good-bye."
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
    _barge_prev: State | None = None  # state to return to if the barge-in candidate is rejected
    _barge_ended: bool = False
    _barge_text: str | None = None  # accepted barge-in transcript, sent once the brain has drained
    _barge_onset: float | None = None
    _reply_done_in_check: bool = False
    _cluster_start_t: float | None = None
    # THINKING but STT for the user's utterance has not returned yet (no SendToBrain fired):
    # speech in this window must not start a barge-in, or the pending transcript gets superseded.
    _awaiting_transcript: bool = False
    _barge_cancel: bool = False  # accepted barge-in was a pure cancel ("stop"): nothing to send
    _holdoff_until: float | None = None
    history: list[tuple[float, State]] = field(default_factory=list)
    on_transition: Callable[[State, State, float], None] | None = None  # debug log hook

    @property
    def capturing(self) -> bool:
        """True while the user's current utterance is still open (audio belongs to it)."""
        if self.state is State.USER_SPEAKING:
            return True
        if self.state is State.BARGE_CHECK:
            return not self._barge_ended
        return self.state is State.INTERRUPTING and self._pending_end is None

    # ------------------------------------------------------------------ util
    def _go(self, s: State, now: float) -> None:
        if s is not self.state:
            prev, self.state = self.state, s
            self.history.append((now, s))
            if self.on_transition is not None:
                self.on_transition(prev, s, now)

    def _reset_runs(self) -> None:
        self._speech_run_ms = 0.0
        self._silence_run_ms = 0.0

    # ---------------------------------------------------------------- events
    def start(self, now: float) -> list[Action]:
        self._last_activity_t = now
        self._awaiting_transcript = False
        self._reset_runs()
        self._go(State.LISTENING, now)
        return []

    def stop(self, now: float, reason: str = "user") -> list[Action]:
        acts: list[Action] = []
        self._awaiting_transcript = False
        if self.state in (State.SPEAKING, State.THINKING, State.INTERRUPTING, State.BARGE_CHECK):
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
            if self._last_speech_t is None or now - self._last_speech_t > self.cfg.onset_gap_ms / 1000.0:
                self._cluster_start_t = now  # first speech after a real gap: where the words begin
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
            if self._holdoff_until is not None:
                if now < self._holdoff_until:
                    self._speech_run_ms = 0.0  # playout tail / device latency: still our own echo
                    self._cluster_start_t = None
                    return []
                self._holdoff_until = None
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
                return self._barge_check(now)
            return []
        if st is State.THINKING:
            if (self.cfg.barge_in_while_thinking and not self._awaiting_transcript
                    and self._speech_run_ms >= self.cfg.barge_in_ms):
                return self._barge_check(now)
            return []
        if st is State.BARGE_CHECK:
            if self._barge_ended:
                return []
            self._last_activity_t = now
            if self._silence_run_ms >= self.cfg.endpoint_ms or (
                    self._utt_start_t is not None and now - self._utt_start_t >= self.cfg.max_utterance_s):
                end = self._last_speech_t if self._last_speech_t is not None else now
                self._barge_ended = True
                self._reset_runs()
                return [UtteranceEnded(end, tentative=True)]
            return []
        if st is State.INTERRUPTING:
            if self._pending_end is None:
                if self._silence_run_ms >= self.cfg.endpoint_ms and self._last_speech_t is not None:
                    self._pending_end = self._last_speech_t
            elif is_speech:
                self._pending_end = None  # user resumed talking
            return []
        return []

    def _onset(self, now: float) -> float:
        """Start of the current words: the start of the sustained run, or earlier if it was preceded
        by short speech separated only by brief gaps ("Stop, list the files": keep "Stop")."""
        start = now - self._speech_run_ms / 1000.0 + self.cfg.frame_ms / 1000.0
        c = self._cluster_start_t
        if c is not None and c < start:
            start = max(c, now - self.cfg.max_onset_lookback_s)
        return start

    def _begin_utterance(self, now: float) -> list[Action]:
        start = self._onset(now)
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
        self._awaiting_transcript = True
        self._go(State.THINKING, now)
        return [UtteranceEnded(end)]

    def _barge_in(self, now: float) -> list[Action]:
        start = self._onset(now)
        self._utt_start_t = start
        self._pending_end = None
        self._drained = False
        self._last_activity_t = now
        self._silence_run_ms = 0.0
        self._go(State.INTERRUPTING, now)
        return [StopPlayback(), InterruptBrain(), UtteranceStarted(start)]

    def _barge_check(self, now: float) -> list[Action]:
        """Phase 1 of barge-in: pause playback and capture; the brain is NOT interrupted yet."""
        start = self._onset(now)
        self._utt_start_t = start
        self._barge_prev = self.state
        self._barge_ended = False
        self._barge_text = None
        self._reply_done_in_check = False
        self._last_activity_t = now
        self._silence_run_ms = 0.0
        self._go(State.BARGE_CHECK, now)
        return [PausePlayback(), UtteranceStarted(start)]

    def _barge_transcript(self, text: str, now: float, reject: str | None = None,
                          onset: float | None = None) -> list[Action]:
        """Phase 2: the candidate's transcript decides between interrupting and resuming."""
        t = text.strip()
        reason = reject or gate_transcript(t, self.cfg.end_phrases, self.cfg.min_words, barge=True,
                                           require_interrupt_word=self.cfg.barge_requires_interrupt_word)
        self._utt_start_t = None
        self._barge_ended = False
        self._reset_runs()
        if reason is not None:
            prev = self._barge_prev or State.LISTENING
            if self._reply_done_in_check:
                prev = State.LISTENING
            self._go(prev, now)
            if prev is State.SPEAKING:  # no fresh grace window after resuming
                self._reply_audio_t = now - self.cfg.barge_in_grace_ms / 1000.0
            return [UtteranceDiscarded(reason, tentative=True), ResumePlayback()]
        if is_end_phrase(t, self.cfg.end_phrases):
            self._go(State.IDLE, now)
            return [StopPlayback(), InterruptBrain(), EndSession("end_phrase")]
        self._drained = False
        self._pending_end = now
        self._go(State.INTERRUPTING, now)
        if is_cancel_intent(t):
            self._barge_text = None
            self._barge_cancel = True
            return [StopPlayback(), InterruptBrain(carry_ok=False)]
        self._barge_text = t
        self._barge_onset = onset
        return [StopPlayback(), InterruptBrain(carry_ok=not starts_with_interrupt_word(t))]

    # -- runtime callbacks -------------------------------------------------
    def submit_text(self, text: str, now: float) -> list[Action]:
        """Typed input (--text mode): behaves like a finished utterance with this transcript."""
        if self.state is State.IDLE:
            return []
        self._go(State.THINKING, now)
        return self.on_transcript(text, now, gate=False, onset=now)

    def on_transcript(self, text: str, now: float, gate: bool = True, reject: str | None = None,
                      onset: float | None = None) -> list[Action]:
        """Result of STT for the utterance released by UtteranceEnded.

        ``reject``: the runtime already decided this transcript is not a turn (e.g. "echo" of
        Claude's own speech); it takes the same path as a filler-gate rejection."""
        self._last_activity_t = now
        if self.state is State.BARGE_CHECK:
            return self._barge_transcript(text, now, reject, onset)
        if self.state is not State.THINKING:
            return []
        self._awaiting_transcript = False
        t = text.strip()
        if not t or not any(c.isalnum() for c in t):
            self._go(State.LISTENING, now)
            self._reset_runs()
            return [UtteranceDiscarded("empty")]
        reason = reject or (gate_transcript(t, self.cfg.end_phrases, self.cfg.min_words) if gate else None)
        if reason is not None:
            self._go(State.LISTENING, now)
            self._reset_runs()
            return [UtteranceDiscarded(reason)]
        if is_end_phrase(t, self.cfg.end_phrases):
            self._go(State.IDLE, now)
            return [EndSession("end_phrase")]
        self._reply_audio_t = None
        return [SendToBrain(t, onset)]

    def on_playback_started(self, now: float) -> list[Action]:
        if self.state is State.BARGE_CHECK:
            if self._barge_prev is State.THINKING:
                self._barge_prev = State.SPEAKING
                self._reply_audio_t = now
            return []
        if self.state is State.THINKING:
            self._reply_audio_t = now
            self._reset_runs()
            self._go(State.SPEAKING, now)
        return []

    def on_reply_finished(self, now: float) -> list[Action]:
        """Brain finished the turn and all queued audio has played out."""
        self._last_activity_t = now
        if self.state is State.BARGE_CHECK:
            self._reply_done_in_check = True
            return []
        if self.state in (State.SPEAKING, State.THINKING):
            self._reply_audio_t = None
            self._reset_runs()
            if self.cfg.post_playout_holdoff_ms > 0:
                self._holdoff_until = now + self.cfg.post_playout_holdoff_ms / 1000.0
            self._go(State.LISTENING, now)
        return []

    def on_drain_complete(self, now: float) -> list[Action]:
        """The interrupted brain turn has reached its ResultMessage."""
        self._drained = True
        if self.state is not State.INTERRUPTING:
            return []
        if self._barge_cancel:
            self._barge_cancel = False
            self._pending_end = None
            self._utt_start_t = None
            self._reply_audio_t = None
            self._reset_runs()
            self._go(State.LISTENING, now)
            return [Cancelled("stop")]
        if self._barge_text is not None:
            text, self._barge_text = self._barge_text, None
            onset, self._barge_onset = self._barge_onset, None
            self._pending_end = None
            self._reset_runs()
            self._reply_audio_t = None
            self._go(State.THINKING, now)
            return [SendToBrain(text, onset)]
        if self._pending_end is not None:
            end = self._pending_end
            self._pending_end = None
            self._reset_runs()
            self._utt_start_t = None
            self._awaiting_transcript = True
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
