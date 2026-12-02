"""Map a spoken utterance to a Claude Code slash command.

Pure functions, no I/O. The session decides what to do with the result:

* ``None``: not a command, send the text as a normal prompt.
* ``SlashMatch(command=None, reason="unavailable")``: the user asked for a
  command that this project does not offer.
* ``needs_confirm=False``: a read-only allowlisted command, run ``prompt``.
* ``needs_confirm=True``: ask the user first (dangerous, not allowlisted,
  unknown or fuzzy match), then use :func:`is_confirmation` /
  :func:`is_denial` on the reply.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

ALLOWED = frozenset({"code-review", "review", "simplify"})
DANGEROUS = frozenset({"clear", "compact", "logout", "login", "init"})

FUZZY_RATIO = 0.8
MAX_FILLER = 2

_FILLER = frozenset(
    {"please", "now", "can", "you", "could", "would", "will", "hey", "claude",
     "ok", "okay", "just", "go", "and", "so", "for", "me"}
)
_RUN_VERBS = frozenset({"run", "execute", "start", "launch", "invoke"})
_DO_VERBS = frozenset({"do"})
_ARTICLES = frozenset({"a", "an", "the"})
# Speech-to-text mishears, applied token by token.
_TOKEN_FIXES = {
    "one": "run", "won": "run", "ran": "run", "runs": "run", "rerun": "run",
    "coat": "code", "codes": "code", "cold": "code", "load": "code",
    "reviews": "review", "reviewed": "review", "preview": "review",
    "simplified": "simplify", "simplifies": "simplify",
    "/": "slash", "slashed": "slash", "flash": "slash",
}


@dataclass
class SlashMatch:
    command: str | None  # e.g. "/code-review"; None when unavailable
    needs_confirm: bool
    reason: str  # allowed | dangerous | not-allowlisted | unknown | fuzzy | unavailable
    prompt: str  # text to send, e.g. "/code-review" or "/review the file"


def _tokens(text: str) -> list[str]:
    t = text.lower().strip()
    t = re.sub(r"^\s*/(?=[a-z])", "slash ", t)  # "/review" -> "slash review"
    t = re.sub(r"\s/(?=[a-z])", " slash ", t)
    t = re.sub(r"[^a-z0-9\-/\s']", " ", t).replace("'", "")
    return [_TOKEN_FIXES.get(w, w) for w in t.split()]


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z\s]", " ", text.lower().replace("'", "")).split())


def _strip_filler(tokens: list[str]) -> list[str] | None:
    kept = [w for w in tokens if w not in _FILLER]
    if len(tokens) - len(kept) > MAX_FILLER:
        return None
    return kept


def _candidates(available: set[str] | None) -> set[str]:
    return set(ALLOWED) | set(DANGEROUS) | set(available or ())


def _classify(name: str, available: set[str] | None, args: str = "",
              fuzzy: bool = False, shadowed: frozenset[str] | set[str] = frozenset()) -> SlashMatch:
    if available is not None and name not in available:
        return SlashMatch(None, False, "unavailable", "")
    prompt = f"/{name}" + (f" {args}" if args else "")
    if fuzzy:
        return SlashMatch(f"/{name}", True, "fuzzy", prompt)
    if name in ALLOWED and name in shadowed:
        return SlashMatch(f"/{name}", True, "project-shadowed", prompt)  # NF-06: not the built-in
    if name in ALLOWED and args:
        return SlashMatch(f"/{name}", True, "allowed-with-args", prompt)  # NF-05: free-form args
    if name in ALLOWED:
        return SlashMatch(f"/{name}", False, "allowed", prompt)
    if name in DANGEROUS:
        return SlashMatch(f"/{name}", True, "dangerous", prompt)
    if available is not None:
        return SlashMatch(f"/{name}", True, "not-allowlisted", prompt)
    return SlashMatch(f"/{name}", True, "unknown", prompt)


def _resolve(words: list[str], available: set[str] | None) -> tuple[str, bool] | None:
    """Exact name, else fuzzy (needs confirm). Returns (name, fuzzy)."""
    if not words:
        return None
    name = "-".join(words)
    known = _candidates(available)
    if name in known:
        return name, False
    best, best_ratio = None, 0.0
    for cand in sorted(known):
        r = difflib.SequenceMatcher(None, name, cand).ratio()
        if r > best_ratio:
            best, best_ratio = cand, r
    if best is not None and best_ratio >= FUZZY_RATIO:
        return best, True
    return None


def _raw_args(text: str, name_words: int) -> str | None:
    """The original words after the spoken "slash <name>" (no token fixes: "/" stays "/")."""
    words = text.strip().split()
    for i, w in enumerate(words):
        lw = w.lower().strip(",.!?")
        if lw in ("slash", "slashed", "flash", "/"):
            rest = words[i + 1 + name_words:]
            break
        if lw.startswith("/") and len(lw) > 1:
            rest = words[i + name_words:]
            break
    else:
        return None
    s = " ".join(rest).strip()
    s = s.rstrip(",!?")
    if s.endswith(".") and not s.endswith("/."):
        s = s[:-1]
    return s


def map_spoken_command(text: str, available: set[str] | None = None,
                       shadowed: frozenset[str] | set[str] = frozenset()) -> SlashMatch | None:
    tokens = _tokens(text)
    if not tokens:
        return None
    # Generic "slash <name> [args]" form, may be preceded by a run verb/filler.
    if "slash" in tokens:
        i = tokens.index("slash")
        head = _strip_filler(tokens[:i])
        if head is None or any(w not in _RUN_VERBS for w in head):
            return None
        rest = tokens[i + 1:]
        if not rest:
            return None
        known = _candidates(available)
        # Prefer a two-word name ("slash code review") when it is known.
        if len(rest) >= 2 and "-".join(rest[:2]) in known:
            name, args = "-".join(rest[:2]), rest[2:]
        else:
            name, args = rest[0], rest[1:]
        raw = _raw_args(text, 1 + name.count("-") if "-".join(rest[:2]) == name and len(rest) >= 2
                        and name.count("-") == 1 else 1)
        if raw is not None:
            args = raw.split()  # NF-11: keep "/" and paths exactly as spoken
        res = _resolve([name], available)
        if res is None:
            return _classify(name, available, " ".join(args), shadowed=shadowed)
        return _classify(res[0], available, " ".join(args), fuzzy=res[1], shadowed=shadowed)

    words = _strip_filler(tokens)
    if words is None or not words:
        return None
    verb = None
    if words[0] in _RUN_VERBS or words[0] in _DO_VERBS:
        verb, words = words[0], words[1:]
        if words and words[0] in _ARTICLES:
            words = words[1:]
        if words and words[-1] == "command":
            words = words[:-1]
    if not words or len(words) > 3:
        return None
    if verb is None and len(words) == 1:
        return None  # NF-09: a lone "review" / "simplify" is a normal request; needs "run"/"slash"
    res = _resolve(words, available)
    if res is not None:
        return _classify(res[0], available, fuzzy=res[1], shadowed=shadowed)
    # Unknown single name: only "run <name>" for a command that actually exists (discovered from
    # the session, or a built-in dangerous one). "run tests" stays a normal request.
    if (
        verb in _RUN_VERBS
        and len(words) == 1
        and re.fullmatch(r"[a-z][a-z0-9\-]*", words[0])
        and (words[0] in DANGEROUS or (available is not None and words[0] in _candidates(available)))
    ):
        return _classify(words[0], available, shadowed=shadowed)
    return None


# NF-04 / R3-03: only the two-word phrase "yes, do it" confirms a tool or a pending command
# (also "yes do it please"). A bare "yes" is too weak: STT turns "yeah" into "Yes", and anyone in
# the room or a TV says it. Those weak yeses DENY (fail closed, with a spoken hint).
_YES = frozenset({"yes do it"})
_YES_SUFFIX = frozenset({"please"})
_WEAK_YES = frozenset({
    "yes", "yeah", "yep", "yup", "yes sir", "yes please", "yeah please", "go ahead", "confirm", "confirmed",
    "yes go ahead", "do it", "sure", "yes yes", "yes confirm", "go for it", "yes sure",
})
_NO = {
    "no", "nope", "nah", "cancel", "stop", "dont", "do not", "never mind",
    "nevermind", "forget it", "abort", "dont do it", "do not do it", "dont run it",
}


def _phrase_set_match(text: str, phrases: set[str]) -> bool:
    words = _norm(text).split()
    if not words:
        return False
    # The whole reply must be made of yes/no phrases (and "please"/"it"),
    # so "yes but first explain" is not a confirmation.
    i = 0
    hit = False
    while i < len(words):
        for n in (4, 3, 2, 1):
            chunk = " ".join(words[i:i + n])
            if len(words[i:i + n]) == n and chunk in phrases:
                i += n
                hit = True
                break
        else:
            if words[i] in {"please", "it", "thanks", "now"}:
                i += 1
                continue
            return False
    return hit


def is_denial(text: str) -> bool:
    return _phrase_set_match(text, _NO)


def is_confirmation(text: str) -> bool:
    """The WHOLE utterance is "yes, do it" (optionally followed by "please")."""
    if is_denial(text):
        return False
    words = _norm(text).split()
    while len(words) > 1 and words[-1] in _YES_SUFFIX:
        words = words[:-1]
    return " ".join(words) in _YES


def is_weak_yes(text: str) -> bool:
    """R3-03: a bare "yes" / "yeah" / "yes sir" / "go ahead" / "confirm": not a confirmation;
    while a question is pending it cancels it (fail closed)."""
    if is_confirmation(text) or is_denial(text):
        return False
    words = _norm(text).split()
    while len(words) > 1 and words[-1] in {"please", "now", "thanks", "sir"}:
        words = words[:-1]
    return " ".join(words) in _WEAK_YES


_RISK_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bgit\s+push\b", "git push"),
    (r"(^|[;&|(\s])(rm|rmdir|shred|unlink)\s|\bfind\b.*\s-delete\b|\bgit\s+clean\b", "delete files"),
    (r"\b(curl|wget|ssh|scp|sftp|rsync|nc|ncat|netcat|telnet|ftp)\b", "use the network"),
    (r"\b(pip3?|pipx|uv\s+pip|npm|pnpm|yarn|brew|apt|apt-get|cargo|gem|go)\s+(install|add)\b", "install packages"),
)


def risk_class(tool_name: str, tool_input: dict[str, object] | None = None) -> str:
    """R3-03: a coarse spoken risk class for a tool call. Never a path or the command text."""
    if tool_name in ("WebFetch", "WebSearch") or tool_name.startswith("mcp__"):
        return "use the network"
    if tool_name in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        return "change files"
    if tool_name == "Bash":
        cmd = str((tool_input or {}).get("command", ""))
        for pat, cls in _RISK_PATTERNS:
            if re.search(pat, cmd):
                return cls
    return "run a command"
