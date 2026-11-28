"""Incremental sentence splitter for streamed LLM text.

Feed text deltas with :meth:`SentenceSplitter.feed`; complete sentences are
returned as soon as they can be decided. Call :meth:`flush` at end of stream.

Handles: common abbreviations (Dr., e.g., U.S.), decimals (3.14), version
numbers, numbered list markers ("1. Foo"), ellipses, closing quotes/brackets
after the terminator, and splits overly long clauses at a comma/semicolon/
colon/dash boundary once they exceed ``max_chars``.
"""

from __future__ import annotations

import re

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "eg", "ie",
    "approx", "inc", "ltd", "co", "corp", "fig", "no", "vol", "dept", "est", "u.s", "u.k",
    "a.m", "p.m", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "mt", "ft", "cf", "al",
}

_TERMINATORS = ".!?"
_CLOSERS = "\"')]}\u201d\u2019"
_SOFT_BREAKS = ",;:\u2014"


class SentenceSplitter:
    def __init__(self, max_chars: int = 220, min_chars: int = 2, first_clause_chars: int = 0) -> None:
        self.max_chars = max_chars
        self.min_chars = min_chars
        # >0: the very first chunk may end at a clause boundary (, ; : dash) once it has at least
        # this many characters, so speech can start before the first full sentence is done.
        self.first_clause_chars = first_clause_chars
        self._emitted = False
        self._buf = ""

    @property
    def pending(self) -> str:
        return self._buf

    def reset(self) -> None:
        self._buf = ""
        self._emitted = False

    def feed(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        while True:
            cut = self._find_boundary(final=False)
            if cut is None:
                break
            sent, self._buf = self._buf[:cut], self._buf[cut:]
            self._emit(sent, out)
        if not self._emitted and self.first_clause_chars > 0:
            cut = self._first_clause_cut(self._buf)
            if cut is not None:
                sent, self._buf = self._buf[:cut], self._buf[cut:]
                self._emit(sent, out)
        # Long clause without terminator: split at a soft boundary.
        while len(self._buf) > self.max_chars:
            cut = self._soft_cut(self._buf)
            sent, self._buf = self._buf[:cut], self._buf[cut:]
            self._emit(sent, out)
        return out

    def flush(self) -> list[str]:
        out: list[str] = []
        rest, self._buf = self._buf, ""
        self._emit(rest, out)
        return out

    # ------------------------------------------------------------------
    def _first_clause_cut(self, buf: str) -> int | None:
        for i, ch in enumerate(buf):
            if ch in _SOFT_BREAKS and i + 1 >= self.first_clause_chars:
                if i + 1 >= len(buf):
                    return None  # need lookahead: "1,000" is not a clause break
                if buf[i + 1].isspace():
                    return i + 1
        return None

    def _emit(self, sent: str, out: list[str]) -> None:
        s = sent.strip()
        if len(s) >= self.min_chars or (s and any(c.isalnum() for c in s)):
            out.append(s)
            self._emitted = True

    def _soft_cut(self, buf: str) -> int:
        window = buf[: self.max_chars]
        best = -1
        for i, ch in enumerate(window):
            if ch in _SOFT_BREAKS and i > self.max_chars // 3:
                best = i + 1
        if best == -1:
            sp = window.rfind(" ")
            best = sp + 1 if sp > 0 else self.max_chars
        return best

    def _find_boundary(self, final: bool) -> int | None:
        buf = self._buf
        n = len(buf)
        i = 0
        while i < n:
            ch = buf[i]
            if ch == "\n" and i + 1 < n and buf[i + 1] == "\n":
                # paragraph break always ends a sentence
                if buf[:i].strip():
                    return i + 2
                i += 2
                continue
            if ch in _TERMINATORS:
                j = i
                while j + 1 < n and buf[j + 1] in _TERMINATORS:
                    j += 1  # "?!", "..."
                k = j + 1
                while k < n and buf[k] in _CLOSERS:
                    k += 1
                if k >= n:
                    return None  # need lookahead to decide
                nxt = buf[k]
                if not nxt.isspace():
                    i = k
                    continue  # "3.14", "e.g.x", "file.py"
                if ch == "." and j == i and self._is_non_terminal_period(buf, i):
                    i = k
                    continue
                if ch == "." and j > i and not self._next_starts_sentence(buf, k):
                    i = k  # ellipsis mid-sentence ("wait... what")
                    continue
                return k
            i += 1
        return None

    @staticmethod
    def _next_starts_sentence(buf: str, k: int) -> bool:
        rest = buf[k:].lstrip()
        return bool(rest) and (rest[0].isupper() or rest[0].isdigit() or rest[0] in "\"'(")

    def _is_non_terminal_period(self, buf: str, i: int) -> bool:
        m = re.search(r"([A-Za-z.]+|\d+)$", buf[:i])
        if not m:
            return False
        word = m.group(1)
        if word.isdigit():
            # numbered list marker: "1." at line start
            start = m.start(1)
            line_start = buf.rfind("\n", 0, start) + 1
            return buf[line_start:start].strip() == "" and len(word) <= 3
        lw = word.lower().rstrip(".")
        if lw in ABBREVIATIONS:
            return True
        if len(word) == 1 and word.isupper():
            return True  # initials "J. Smith"
        return bool(re.fullmatch(r"(?:[a-z]\.)+[a-z]", lw))
