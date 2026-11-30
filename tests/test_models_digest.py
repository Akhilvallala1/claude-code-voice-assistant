"""CT-21: every registry entry is pinned; unpinned downloads are refused; legacy extract is screened."""

from __future__ import annotations

import io
import re
import tarfile

import pytest

from claude_code_voice_assistant import models
from claude_code_voice_assistant.models import REGISTRY, ModelError, ModelManager, ModelSpec


@pytest.mark.parametrize("spec", list(REGISTRY.values()), ids=lambda s: s.id)
def test_registry_entry_has_sha256(spec):
    assert spec.sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", spec.sha256)


def _unpinned():
    return ModelSpec("u", "stt", "whisper", "https://example.invalid/u.onnx", 3, None, False, "u.onnx")


def test_unpinned_download_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("CCVA_ALLOW_UNPINNED", raising=False)
    opened = []
    mm = ModelManager(tmp_path, opener=lambda u: opened.append(u), registry={"u": _unpinned()})
    with pytest.raises(ModelError, match="no pinned sha256"):
        mm.ensure("u", quiet=True)
    assert opened == []


def test_unpinned_download_allowed_with_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CCVA_ALLOW_UNPINNED", "1")
    mm = ModelManager(tmp_path, opener=lambda u: io.BytesIO(b"abc"), registry={"u": _unpinned()})
    assert mm.ensure("u", quiet=True).read_bytes() == b"abc"


def _add(tar, name, data=b"", type_=tarfile.REGTYPE, linkname="", mode=0o644):
    ti = tarfile.TarInfo(name)
    ti.type = type_
    ti.linkname = linkname
    ti.mode = mode
    ti.size = len(data) if type_ == tarfile.REGTYPE else 0
    tar.addfile(ti, io.BytesIO(data) if type_ == tarfile.REGTYPE else None)


def test_legacy_members_skip_non_regular_and_traversal():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        _add(t, "d", type_=tarfile.DIRTYPE, mode=0o777)
        _add(t, "d/ok.onnx", b"x", mode=0o4777)
        _add(t, "d/link", type_=tarfile.SYMTYPE, linkname="ok.onnx")
        _add(t, "d/hard", type_=tarfile.LNKTYPE, linkname="d/ok.onnx")
        _add(t, "d/dev", type_=tarfile.CHRTYPE)
        _add(t, "d/fifo", type_=tarfile.FIFOTYPE)
        _add(t, "../evil", b"x")
        _add(t, "/abs", b"x")
    buf.seek(0)
    with tarfile.open(fileobj=buf) as t:
        ms = models._legacy_members(t)
    names = {m.name: m for m in ms}
    assert set(names) == {"d", "d/ok.onnx"}
    assert names["d/ok.onnx"].mode == 0o755 & (0o4777 | 0o600)
    assert names["d"].mode == 0o755
