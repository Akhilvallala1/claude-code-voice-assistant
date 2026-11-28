"""Self-test: the public repo must not contain secrets or machine-specific absolute paths."""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}
TEXT_EXT = {".py", ".md", ".toml", ".txt", ".yml", ".yaml", ".json", ".jsonl", ".cfg", ".ini", ".example", ""}

# built at runtime so this file itself does not match
PATTERNS = [
    re.compile("sk-" + r"ant-[A-Za-z0-9_\-]{8,}"),
    re.compile("/ho" + r"me/[A-Za-z0-9_]+"),
    re.compile("/wor" + "kspace"),
    re.compile(r"(?i)oauth[_-]?token\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"(?i)(api[_-]?key|secret)\s*[=:]\s*['\"][A-Za-z0-9_\-]{20,}"),
]


def repo_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        for f in filenames:
            p = Path(dirpath) / f
            if p.suffix in TEXT_EXT or f.startswith("."):
                yield p


def test_no_secrets_or_absolute_paths():
    token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    bad = []
    for p in repo_files():
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if token and len(token) > 8 and token in text:
            bad.append(f"{p.relative_to(ROOT)}: contains the live token value")
        for pat in PATTERNS:
            if pat.search(text):
                bad.append(f"{p.relative_to(ROOT)}: matches {pat.pattern[:20]}")
    assert not bad, bad


def test_no_model_files_in_repo():
    heavy = [p for p in ROOT.rglob("*") if p.suffix in (".onnx", ".ort", ".bz2") and ".git" not in p.parts]
    assert heavy == []
    wavs = [p for p in ROOT.rglob("*.wav") if ".git" not in p.parts]
    assert all("fixtures" in p.parts and p.stat().st_size < 200_000 for p in wavs)
