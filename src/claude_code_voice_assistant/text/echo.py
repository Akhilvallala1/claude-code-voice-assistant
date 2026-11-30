"""Self-echo guard: reject transcripts that are just Claude's own TTS heard by the microphone.

Works in every mode (including ``--headphones`` / AEC off). Keeps a rolling window of the
text recently sent to TTS and fuzzy-matches each new transcript against it, stdlib only.
STT of room echo is garbled ("Fail as your privacy" for "Veil is your privacy firewall"),
so the score combines a whole-string ratio, a best partial-window ratio and a fuzzy
token recall (each transcript word matched against a spoken word within a small edit distance).
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

_TOKEN_RE = re.compile(r"[a-z0-9]+")


_NUM = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")


def tokens(text: str) -> list[str]:
    """Lowercase word tokens; small numbers and % spelled out (TTS says "three percent", STT writes "3%")."""
    t = text.lower().replace("'", "").replace("\u2019", "").replace("%", " percent ")
    t = re.sub(r"\b(\d{1,2})\b", lambda m: _NUM[int(m.group(1))] if int(m.group(1)) <= 20 else m.group(1), t)
    return _TOKEN_RE.findall(t)


def _dedup(words: list[str]) -> list[str]:
    """Drop repeated words (STT hallucination loops like "3%. 3%. 4%. 4%. 4%.")."""
    seen: set[str] = set()
    out: list[str] = []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def edit_distance(a: str, b: str, limit: int = 3) -> int:
    """Levenshtein distance (early exit once it exceeds ``limit``)."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def _token_ok(w: str, vocab: set[str]) -> bool:
    if w in vocab:
        return True
    tol = 2 if len(w) >= 6 else 1
    return any(abs(len(v) - len(w)) <= tol and edit_distance(w, v, tol) <= tol for v in vocab)


def token_recall(transcript: str, spoken: str, slack: int = 2) -> float:
    """Fraction of transcript words that fuzzily match spoken words IN ORDER, inside one window of
    ``len(transcript) + slack`` spoken words (echo replays a contiguous stretch; a follow-up that
    merely reuses a few of the same words does not)."""
    tw = tokens(transcript)
    sw = tokens(spoken)
    if not tw or not sw:
        return 0.0
    size = len(tw) + slack
    best = 0
    for i in range(max(1, len(sw) - size + 1)):
        win = sw[i:i + size]
        # longest common subsequence with fuzzy word equality
        prev = [0] * (len(win) + 1)
        for w in tw:
            cur = [0]
            for j, v in enumerate(win, 1):
                cur.append(prev[j - 1] + 1 if _token_ok(w, {v}) else max(prev[j], cur[j - 1]))
            prev = cur
        best = max(best, prev[-1])
        if best == len(tw):
            break
    return best / len(tw)


def partial_ratio(transcript: str, spoken: str) -> float:
    """Best SequenceMatcher ratio of the transcript against similar-length word windows of ``spoken``."""
    t = " ".join(tokens(transcript))
    sw = tokens(spoken)
    if not t or not sw:
        return 0.0
    n = len(t.split())
    best = 0.0
    for size in {max(1, n - 1), n, n + 1}:
        for i in range(max(1, len(sw) - size + 1)):
            r = SequenceMatcher(None, t, " ".join(sw[i:i + size]), autojunk=False).ratio()
            best = max(best, r)
    return best


def substring_match(transcript: str, spoken: str) -> bool:
    """True if the transcript is (fuzzily) a contiguous run of the spoken words: a prefix of the
    sentence with 2+ words, or anywhere inside it with 3+ words ("I looked at the project")."""
    tw = tokens(transcript)
    sw = tokens(spoken)
    if len(tw) < 2 or len(tw) > len(sw):
        return False
    for i in range(len(sw) - len(tw) + 1):
        if i > 0 and len(tw) < 3:
            break
        if all(_token_ok(w, {v}) for w, v in zip(tw, sw[i:i + len(tw)], strict=True)):
            return True
    return False


def echo_score(transcript: str, spoken: str) -> float:
    if substring_match(transcript, spoken):
        return 1.0
    tw = tokens(transcript)
    if len(tw) >= 4 and len(set(tw)) <= len(tw) // 2:
        transcript = " ".join(_dedup(tw))  # repetitive hallucination: score its distinct words
    return _echo_score(transcript, spoken)


def _echo_score(transcript: str, spoken: str) -> float:
    """0..1: max of the whole-string ratio and the mean of (partial window ratio, ordered token recall)."""
    t = " ".join(tokens(transcript))
    s = " ".join(tokens(spoken))
    if not t or not s:
        return 0.0
    full = SequenceMatcher(None, t, s, autojunk=False).ratio()
    return max(full, 0.5 * partial_ratio(transcript, spoken) + 0.5 * token_recall(transcript, spoken))


@dataclass
class EchoMatch:
    is_echo: bool
    score: float
    matched: str = ""


class SpokenEchoGuard:
    """Rolling window of recently spoken text; ``check`` says whether a transcript is self-echo.

    Text similarity alone never decides (NF-01/NF-02): a transcript can only be echo if its
    speech ONSET overlapped real playout or started within ``echo_tail_s`` after the last
    played frame (``audible``). Anything that starts later is the user, even if it repeats
    Claude's words. Inside that window ``playing_threshold`` applies (STT of echo is garbled).
    """

    def __init__(self, window_s: float = 30.0, echo_tail_s: float = 0.7, threshold: float = 0.65,
                 clock: Callable[[], float] = time.monotonic, playing_threshold: float = 0.55) -> None:
        self.window_s = window_s
        self.echo_tail_s = echo_tail_s
        self.threshold = threshold
        self.playing_threshold = min(playing_threshold, threshold)
        self.clock = clock
        self._spoken: deque[tuple[float, str]] = deque()
        self._last_playback: float | None = None

    def record(self, text: str, now: float | None = None) -> None:
        """Text handed to TTS (sentences and status lines)."""
        if text and text.strip():
            now = self.clock() if now is None else now
            self._spoken.append((now, text.strip()))
            self.note_playback(now)

    def note_playback(self, now: float | None = None) -> None:
        """Playback is (still) audible at ``now``."""
        self._last_playback = self.clock() if now is None else now

    def active_texts(self, now: float | None = None) -> list[str]:
        now = self.clock() if now is None else now
        last = self._last_playback
        if last is not None and now - last <= self.echo_tail_s:
            return [s for _, s in self._spoken]  # still playing or within the room-echo tail
        # the window counts from when a sentence was last audible (a long reply keeps it fresh)
        ref = last if last is not None else now
        keep = [(t, s) for t, s in self._spoken if now - max(t, ref) <= self.window_s]
        self._spoken = deque(keep)
        return [s for _, s in keep]

    def check(self, transcript: str, now: float | None = None, onset: float | None = None,
              audible: bool | None = None) -> EchoMatch:
        """``onset``: when the utterance's speech began (default ``now``). ``audible``: the caller's
        playout-timing verdict for that onset; default: onset within the tail of ``note_playback``."""
        if audible is None:
            audible = self.in_tail(onset if onset is not None else now)
        if not audible:
            return EchoMatch(False, 0.0)
        texts = self.active_texts(now)
        if not texts or not tokens(transcript):
            return EchoMatch(False, 0.0)
        # sentences individually, joined (echo spanning a sentence boundary), and split on
        # sentence punctuation (prefix of any played sentence)
        parts = [p for t in texts for p in re.split(r"(?<=[.!?])\s+", t) if p.strip()]
        cands = list(dict.fromkeys(texts + parts + [" ".join(texts)]))
        best, which = 0.0, ""
        for s in cands:
            sc = echo_score(transcript, s)
            if sc > best:
                best, which = sc, s
        return EchoMatch(best >= self.playing_threshold, best, which)

    def in_tail(self, now: float | None = None) -> bool:
        """Playback is audible or ended less than ``echo_tail_s`` ago."""
        now = self.clock() if now is None else now
        return self._last_playback is not None and now - self._last_playback <= self.echo_tail_s
