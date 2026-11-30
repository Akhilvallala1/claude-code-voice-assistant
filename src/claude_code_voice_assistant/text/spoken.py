"""Streaming parser for ``<spoken>...</spoken>`` and the backup speech filter."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

OPEN = "<spoken>"
CLOSE = "</spoken>"


@dataclass
class SpokenChunk:
    """Output of :meth:`SpokenTagParser.feed`."""

    display: str = ""  # text to print on screen (tags removed)
    spoken: str = ""  # text inside <spoken> to be spoken
    visible: str = ""  # everything, in order, with the tags removed (what the screen shows)
    tag_closed: bool = False


@dataclass
class SpokenTagParser:
    """Incrementally extracts the content of ``<spoken>`` tags.

    The tag may be split across arbitrary delta boundaries. Tags that appear
    inside fenced code blocks (```), or inline code (`) are ignored, so code
    containing the literal string ``<spoken>`` is not spoken. Multiple tags are
    supported: ``tag_texts`` keeps each tag's content separately so the session can
    speak only the last one. Tag matching is case-insensitive.
    """

    _buf: str = ""
    inside: bool = False
    found: bool = False
    _in_fence: bool = False
    _in_inline: bool = False
    _line_start: bool = True
    full_text: list[str] = field(default_factory=list)
    tag_texts: list[str] = field(default_factory=list)  # content of each <spoken> tag, in order

    def feed(self, delta: str) -> SpokenChunk:
        self.full_text.append(delta)
        self._buf += delta
        return self._drain(final=False)

    def finish(self) -> SpokenChunk:
        return self._drain(final=True)

    @property
    def raw_text(self) -> str:
        return "".join(self.full_text)

    # ------------------------------------------------------------------
    def _drain(self, final: bool) -> SpokenChunk:
        out = SpokenChunk()
        buf = self._buf
        i = 0
        n = len(buf)
        while i < n:
            ch = buf[i]
            # fenced code detection (``` at line start)
            if ch == "`":
                if buf.startswith("```", i):
                    if self._line_start or self._in_fence:
                        self._in_fence = not self._in_fence
                        self._emit(out, "```")
                        i += 3
                        self._line_start = False
                        continue
                elif n - i < 3 and not final and "```".startswith(buf[i:]):
                    break  # wait for more to decide
                if not self._in_fence:
                    self._in_inline = not self._in_inline
                self._emit(out, ch)
                i += 1
                self._line_start = False
                continue
            if ch == "<" and not self._in_fence and not self._in_inline:
                tag = CLOSE if self.inside else OPEN
                low = buf[i : i + len(tag)].lower()
                if low == tag:
                    if self.inside:
                        self.inside = False
                        out.tag_closed = True
                    else:
                        self.inside = True
                        self.found = True
                        self.tag_texts.append("")
                    i += len(tag)
                    continue
                if tag.startswith(low) and i + len(low) == n and not final:
                    break  # partial tag at end of buffer, wait
                # stray "</spoken>" when not inside: drop it as well
                if not self.inside and buf[i : i + len(CLOSE)].lower() == CLOSE:
                    i += len(CLOSE)
                    continue
                if not self.inside and CLOSE.startswith(buf[i:].lower()) and not final:
                    break
            if ch == "\n":
                self._line_start = True
                self._in_inline = False
            elif not ch.isspace():
                self._line_start = False
            self._emit(out, ch)
            i += 1
        self._buf = buf[i:]
        if final and self._buf:
            self._emit(out, self._buf)
            self._buf = ""
        return out

    def _emit(self, out: SpokenChunk, s: str) -> None:
        out.visible += s
        if self.inside:
            out.spoken += s
            if self.tag_texts:
                self.tag_texts[-1] += s
        else:
            out.display += s


# ----------------------------------------------------------------------
# Backup filter: used when Claude did not produce a <spoken> tag.

_FENCE_RE = re.compile(r"```.*?(?:```|\Z)", re.S)
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.I)
_EXT = (r"(?:py|pyi|js|mjs|cjs|ts|tsx|jsx|json|toml|yaml|yml|md|rst|txt|rs|go|java|kt|c|h|cc|cpp|hpp|sh|cfg|ini|"
        r"lock|html|css|env|log|csv|xml|sql|ipynb|rb|php|swift|lua)")
_PATH_RE = re.compile(
    r"(?:(?<=[\s(\[\"'])|^)(?:~|\.{1,2})?(?:[/\\][\w.\-@]+)+[/\\]?"  # /abs, ~/x, ./x
    r"|\b[\w\-.]+(?:[/\\][\w.\-@]+){2,}[/\\]?"  # a/b/c
    r"|\b[\w\-]+[/\\][\w\-@.]*\." + _EXT + r"\b"  # dir/file.ext
    r"|\b[\w\-]+(?:\.[\w\-]+)*\." + _EXT + r"\b"  # file.ext
    r"|(?:(?<=[\s(\[\"'])|^)\.[A-Za-z][\w\-]*(?:\.[\w\-]+)*"  # dotfiles: .env, .gitignore
)
# Secrets and token-like strings are never read aloud.
_SECRET_RE = re.compile(
    r"\b(?:sk|pk|rk|ghp|gho|ghs|xox[abprs])[-_][\w\-]+"
    r"|\b[0-9a-fA-F]{20,}\b"
    r"|(?<![\w/+])(?=[\w+/\-]*\d)(?=[\w+/\-]*[A-Za-z])[\w+/\-]{20,}={0,2}(?![\w/+])"
)
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$", re.M)
_HEADER_RE = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.M)
# Asterisk/tilde emphasis anywhere; underscore emphasis only at word boundaries (keeps snake_case).
_EMPH_RE = re.compile(r"(\*\*|\*|~~)(?=\S)(.+?)(?<=\S)\1|(?<!\w)(__|_)(?=\S)(.+?)(?<=\S)\3(?!\w)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_RE = re.compile(r"</?[A-Za-z][^>]*>")
_HR_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", re.M)

NOTHING_SPEAKABLE = "I replied on screen."


def _emph(m: re.Match) -> str:
    return m.group(2) if m.group(2) is not None else m.group(4)


def _inline_code(m: re.Match) -> str:
    """Inline code naming a file or URL becomes "a file"/"a link" (keeps the sentence whole)."""
    inner = m.group(0)[1:-1].strip()
    if _URL_RE.fullmatch(inner):
        return " a link "
    if _PATH_RE.fullmatch(inner):
        return " a file "
    if re.search(r"\s", inner):
        return " a command "  # `rm -rf build`: dropped as one unit, the sentence stays whole
    return " "


def _path_sub(m: re.Match) -> str:
    """A path becomes "a file"; a sentence period swallowed by the path match is kept (CT-19)."""
    return " a file. " if m.group(0).endswith(".") and not m.group(0).endswith("..") else " a file "


def _redact(t: str) -> str:
    """URLs -> "a link", paths -> "a file", secrets and token-like strings dropped."""
    t = _URL_RE.sub(" a link ", t)
    t = _SECRET_RE.sub(" ", t)
    t = _PATH_RE.sub(_path_sub, t)
    return re.sub(r"\b(a (?:file|link))(?:\s+\1\b)+", r"\1", t)


def _tidy(t: str) -> str:
    t = re.sub(r"\s+([.,!?;:])", r"\1", t)
    t = re.sub(r"([.!?])(?:\s*[.,;:])+", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def strip_for_speech(text: str) -> str:
    t = _FENCE_RE.sub(" ", text)
    t = _INLINE_CODE_RE.sub(_inline_code, t)
    t = _LINK_RE.sub(r"\1", t)
    t = _URL_RE.sub(" a link ", t)
    t = _TABLE_ROW_RE.sub(" ", t)
    t = _HR_RE.sub(" ", t)
    t = _HEADER_RE.sub("", t)
    t = _BULLET_RE.sub("", t)
    t = _HTML_RE.sub(" ", t)
    t = _redact(t)
    t = _EMPH_RE.sub(_emph, t)
    t = re.sub(r"[*#|>`]+", " ", t)
    # bullets/headers become sentence-like lines
    lines = [ln.strip() for ln in t.splitlines()]
    parts = []
    for ln in lines:
        if not ln:
            continue
        if ln[-1] not in ".!?:;,":
            ln += "."
        parts.append(ln)
    t = " ".join(parts)
    t = re.sub(r"\s+([.,!?;:])", r"\1", t)
    t = re.sub(r"([.,!?;:])(?:\s*[.,;:])+", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def backup_speech(text: str, max_sentences: int = 2) -> str:
    """Speakable summary of a reply that had no ``<spoken>`` tag."""
    from .splitter import SentenceSplitter

    cleaned = strip_for_speech(text)
    sp = SentenceSplitter(max_chars=10_000)
    sents = sp.feed(cleaned) + sp.flush()
    sents = [s for s in sents if sum(c.isalpha() for c in s) >= 2]
    if not sents:
        return NOTHING_SPEAKABLE
    return " ".join(sents[:max_sentences])


def clean_spoken(text: str) -> str:
    """Light cleanup of tag content before TTS (defensive: strip markdown/code)."""
    t = _INLINE_CODE_RE.sub(_inline_code, text)
    t = _redact(t)
    t = _EMPH_RE.sub(_emph, t)
    t = re.sub(r"[*#`|]+", " ", t)
    return _tidy(t)


_LIST_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.M)


def speakable_tag(text: str, max_chars: int = 600) -> str:
    """Content of a ``<spoken>`` tag made safe for TTS.

    The tag should already be 1-3 plain sentences; if Claude put markdown in it anyway, code
    fences, inline code, tables, headings, list markers, URLs and paths are removed (never read
    aloud), and an overlong tag is cut at a sentence boundary near ``max_chars``. The caller
    additionally caps the number of sentences.
    """
    t = strip_for_speech(text) if (_FENCE_RE.search(text) or _TABLE_ROW_RE.search(text)
                                   or _HEADER_RE.search(text) or _LIST_LINE_RE.search(text)
                                   or "\n" in text.strip()) else text
    t = clean_spoken(t)
    if len(t) > max_chars:
        cut = max(t.rfind(". ", 0, max_chars), t.rfind("! ", 0, max_chars), t.rfind("? ", 0, max_chars))
        t = t[: cut + 1] if cut > 0 else t[:max_chars].rsplit(" ", 1)[0] + "."
    return t.strip()
