"""Model registry and downloader (official sherpa-onnx GitHub release assets)."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    kind: str  # "vad" | "stt" | "tts"
    family: str  # silero | ten | moonshine | whisper | piper | kokoro
    url: str
    size: int  # exact byte size of the release asset
    sha256: str | None  # required; None is refused unless CCVA_ALLOW_UNPINNED=1
    archive: bool  # tar.bz2 (extracted to a directory) vs a single file
    dir_name: str  # extracted top-level directory or file name
    description: str = ""
    sample_rate: int | None = None


def _a(tag: str, name: str) -> str:
    return f"{RELEASE}/{tag}/{name}"


# Sizes and sha256 digests were read from the GitHub releases API for the
# asr-models / tts-models tags on 2026-11-28; URLs were checked with HEAD. Assets
# the API publishes no digest for (whisper-*, streaming-zipformer-20m) were
# downloaded and hashed on 2026-11-30.
REGISTRY: dict[str, ModelSpec] = {
    s.id: s
    for s in [
        ModelSpec("silero-vad", "vad", "silero", _a("asr-models", "silero_vad.onnx"), 643854,
                  "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6", False,
                  "silero_vad.onnx", "Silero VAD v5 (default VAD)"),
        ModelSpec("ten-vad", "vad", "ten", _a("asr-models", "ten-vad.onnx"), 332211,
                  "718cb7eef47e3cf5ddbe7e967a7503f46b8b469c0706872f494dfa921b486206", False,
                  "ten-vad.onnx", "TEN VAD (optional)"),
        ModelSpec("moonshine-tiny-en", "stt", "moonshine",
                  _a("asr-models", "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2"), 29858559,
                  "9ec31b342d8fa3240c3b81b8f82e1cf7e3ac467c93ca5a999b741d5887164f8d", True,
                  "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27",
                  "Moonshine tiny English, quantized (smallest, ~30 MB)"),
        ModelSpec("moonshine-base-en", "stt", "moonshine",
                  _a("asr-models", "sherpa-onnx-moonshine-base-en-quantized-2026-02-27.tar.bz2"), 111266225,
                  "43232c1d13013d37317163baec3135bd771a186a4356f28c889bab453bb0e891", True,
                  "sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
                  "Moonshine base English, quantized (default STT)"),
        ModelSpec("whisper-tiny-en", "stt", "whisper", _a("asr-models", "sherpa-onnx-whisper-tiny.en.tar.bz2"),
                  118071777, "2bd6cf965c8bb3e068ef9fa2191387ee63a9dfa2a4e37582a8109641c20005dd",
                  True, "sherpa-onnx-whisper-tiny.en", "Whisper tiny.en (int8 used if present)"),
        ModelSpec("whisper-base-en", "stt", "whisper", _a("asr-models", "sherpa-onnx-whisper-base.en.tar.bz2"),
                  208576005, "475bc7052ce299c007f6d5d5407ba8601f819a2867f6eecee510ed17df581542",
                  True, "sherpa-onnx-whisper-base.en", "Whisper base.en (int8 used if present)"),
        ModelSpec("streaming-zipformer", "stt", "zipformer-streaming",
                  _a("asr-models", "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06.tar.bz2"), 57267600,
                  "c8676e5ff9ac2a85296e53ee0fd4d5fb1db6770e7a7647166eeafe349ade6834", True,
                  "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06",
                  "Streaming zipformer English (Kroko), decodes while you speak"),
        ModelSpec("streaming-zipformer-20m", "stt", "zipformer-streaming",
                  _a("asr-models", "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2"), 127887156,
                  "9c559283e8498d3fe95913c79ca1cb454bb26281ac2b102b41306c7d752765d9", True, "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
                  "Streaming zipformer English 20M (int8 used), decodes while you speak"),
        ModelSpec("piper-lessac-medium", "tts", "piper",
                  _a("tts-models", "vits-piper-en_US-lessac-medium-int8.tar.bz2"), 20969179,
                  "f1c6d0295cf16087b05f80fdca5b44daca5cd78e2c425d419a42ba34929805f9", True,
                  "vits-piper-en_US-lessac-medium-int8", "Piper en_US lessac medium int8 (default TTS)", 22050),
        ModelSpec("piper-amy-low", "tts", "piper", _a("tts-models", "vits-piper-en_US-amy-low-int8.tar.bz2"),
                  21099246, "93070ac9fadf512e56c46bdd0c5d2ce96b424fdc4e683d560167410bd2c4df7d", True,
                  "vits-piper-en_US-amy-low-int8", "Piper en_US amy low int8 (fastest)", 16000),
        ModelSpec("kokoro-en", "tts", "kokoro", _a("tts-models", "kokoro-int8-en-v0_19.tar.bz2"), 103248205,
                  "c9f0dd393615805b0bab050c340834d5e684e732aec91c0e860cd30e982c08bd", True,
                  "kokoro-int8-en-v0_19", "Kokoro English int8 v0.19 (higher quality, slower)", 24000),
    ]
}

DEFAULT_VAD = "silero-vad"
DEFAULT_STT = "moonshine-base-en"
DEFAULT_TTS = "piper-lessac-medium"


class ModelError(RuntimeError):
    pass


def default_model_dir() -> Path:
    env = os.environ.get("CCVA_MODEL_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "claude-code-voice-assistant" / "models"


def cache_dir() -> Path:
    return Path.home() / ".cache" / "claude-code-voice-assistant"


Progress = Callable[[int, int], None]
Opener = Callable[[str], object]  # returns a file-like with .read() and optional .headers


def _stderr_progress(name: str) -> Progress:
    last = [-1]

    def cb(done: int, total: int) -> None:
        pct = int(done * 100 / total) if total else 0
        if pct != last[0] and (pct % 5 == 0 or done == total):
            last[0] = pct
            sys.stderr.write(f"\r  downloading {name}: {pct:3d}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)")
            if done >= total:
                sys.stderr.write("\n")
            sys.stderr.flush()

    return cb


def _default_opener(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "claude-code-voice-assistant"})
    return urllib.request.urlopen(req, timeout=60)  # noqa: S310 (https URL from the registry)


def _safe_extract(tar: tarfile.TarFile, dest: Path) -> None:
    dest_r = dest.resolve()
    for m in tar.getmembers():
        target = (dest / m.name).resolve()
        if not (str(target) == str(dest_r) or str(target).startswith(str(dest_r) + os.sep)):
            raise ModelError(f"unsafe path in archive: {m.name}")
        if m.issym() or m.islnk():
            link = (target.parent / m.linkname).resolve()
            if not str(link).startswith(str(dest_r) + os.sep):
                raise ModelError(f"unsafe link in archive: {m.name}")
    if sys.version_info >= (3, 12):
        tar.extractall(dest, filter="data")
    else:  # pragma: no cover - exercised on older pythons in CI
        tar.extractall(dest, members=_legacy_members(tar))


def _legacy_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    """Pre-3.12 stand-in for ``filter="data"``: regular files and dirs only, sane modes."""
    out: list[tarfile.TarInfo] = []
    for m in tar.getmembers():
        name = m.name.replace("\\", "/")
        if not (m.isreg() or m.isdir()):
            continue  # symlinks, hard links, devices, fifos
        if name.startswith("/") or ".." in name.split("/") or os.path.isabs(m.name):
            continue
        m.mode = (m.mode | 0o600) & 0o755 if m.isreg() else 0o755
        m.uid = m.gid = 0
        m.uname = m.gname = ""
        out.append(m)
    return out


class ModelManager:
    def __init__(self, root: Path | None = None, opener: Opener | None = None,
                 registry: dict[str, ModelSpec] | None = None) -> None:
        self.root = Path(root) if root else default_model_dir()
        self.opener = opener or _default_opener
        self.registry = registry if registry is not None else REGISTRY

    def spec(self, model_id: str) -> ModelSpec:
        try:
            return self.registry[model_id]
        except KeyError:
            raise ModelError(f"unknown model {model_id!r}; known: {', '.join(sorted(self.registry))}") from None

    def path(self, model_id: str) -> Path:
        return self.root / self.spec(model_id).dir_name

    def is_present(self, model_id: str) -> bool:
        p = self.path(model_id)
        if self.spec(model_id).archive:
            return p.is_dir() and (p / ".ccva-complete").exists()
        return p.is_file() and p.stat().st_size == self.spec(model_id).size

    def list(self) -> list[tuple[ModelSpec, bool]]:
        return [(s, self.is_present(s.id)) for s in self.registry.values()]

    def ensure(self, model_id: str, progress: Progress | None = None, quiet: bool = False) -> Path:
        spec = self.spec(model_id)
        if self.is_present(model_id):
            return self.path(model_id)
        self.root.mkdir(parents=True, exist_ok=True)
        if progress is None and not quiet:
            progress = _stderr_progress(spec.id)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{spec.id}-", dir=self.root))
        try:
            blob = tmp_dir / "download.part"
            self._download(spec, blob, progress)
            if spec.archive:
                ex = tmp_dir / "extract"
                ex.mkdir()
                try:
                    with tarfile.open(blob, "r:*") as tar:
                        _safe_extract(tar, ex)
                except tarfile.TarError as e:
                    raise ModelError(f"{spec.id}: archive is corrupt: {e}") from e
                src = ex / spec.dir_name
                if not src.is_dir():
                    entries = [p for p in ex.iterdir()]
                    if len(entries) == 1 and entries[0].is_dir():
                        src = entries[0]
                    else:
                        raise ModelError(f"{spec.id}: archive does not contain {spec.dir_name}/")
                (src / ".ccva-complete").write_text(spec.url + "\n", encoding="utf-8")
                final = self.path(model_id)
                if final.exists():
                    shutil.rmtree(final)
                os.replace(src, final)  # atomic on the same filesystem
            else:
                os.replace(blob, self.path(model_id))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return self.path(model_id)

    def _download(self, spec: ModelSpec, dest: Path, progress: Progress | None) -> None:
        if not spec.sha256 and os.environ.get("CCVA_ALLOW_UNPINNED") != "1":
            raise ModelError(f"{spec.id}: no pinned sha256; refusing to download "
                             "(set CCVA_ALLOW_UNPINNED=1 to override)")
        resp: Any
        try:
            resp = self.opener(spec.url)
        except Exception as e:  # network errors
            raise ModelError(f"{spec.id}: download failed: {e}") from e
        headers = getattr(resp, "headers", None)
        total = spec.size
        if headers is not None:
            cl = headers.get("Content-Length")
            if cl and int(cl) != spec.size:
                raise ModelError(f"{spec.id}: unexpected size {cl} (expected {spec.size})")
        h = hashlib.sha256()
        done = 0
        try:
            with dest.open("wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if done > spec.size:
                        raise ModelError(f"{spec.id}: download larger than expected {spec.size} bytes")
                    if progress:
                        progress(done, total)
        finally:
            close = getattr(resp, "close", None)
            if close:
                close()
        if done != spec.size:
            raise ModelError(f"{spec.id}: size mismatch: got {done} bytes, expected {spec.size}")
        if spec.sha256 and h.hexdigest() != spec.sha256:
            raise ModelError(f"{spec.id}: sha256 mismatch (got {h.hexdigest()[:12]}..., expected {spec.sha256[:12]}...)")


# ---------------------------------------------------------------------------
# Locating files inside an extracted model directory.

def _pick(d: Path, patterns: list[str], prefer_int8: bool = True) -> Path | None:
    cands: list[Path] = []
    for pat in patterns:
        cands += sorted(d.glob(pat))
    if not cands:
        return None
    if prefer_int8:
        q = [c for c in cands if "int8" in c.name or "quant" in c.name]
        if q:
            return q[0]
    else:
        nq = [c for c in cands if "int8" not in c.name]
        if nq:
            return nq[0]
    return cands[0]


def find_files(family: str, d: Path) -> dict[str, str]:
    """Return the sherpa-onnx config paths for an extracted model directory."""
    d = Path(d)
    out: dict[str, Path | None] = {}
    if family == "moonshine":
        pre = _pick(d, ["*preprocess*.onnx", "*preprocess*.ort"])
        out["tokens"] = _pick(d, ["tokens.txt", "*tokens*.txt"])
        if pre is not None:  # moonshine v1 layout
            out.update(preprocessor=pre, encoder=_pick(d, ["*encode*.onnx", "*encode*.ort"]),
                       uncached_decoder=_pick(d, ["*uncached*.onnx", "*uncached*.ort"]),
                       cached_decoder=_pick(d, ["cached*.onnx", "cached*.ort"]))
        else:  # v2 layout (encoder + merged decoder)
            out.update(encoder=_pick(d, ["*encoder*.onnx", "*encoder*.ort"]),
                       decoder=_pick(d, ["*decoder*.onnx", "*decoder*.ort"]))
    elif family == "zipformer-streaming":
        out.update(encoder=_pick(d, ["encoder*.onnx", "*encoder*.onnx"]),
                   decoder=_pick(d, ["decoder*.onnx", "*decoder*.onnx"]),
                   joiner=_pick(d, ["joiner*.onnx", "*joiner*.onnx"]), tokens=_pick(d, ["tokens.txt"]))
    elif family == "whisper":
        out.update(encoder=_pick(d, ["*encoder*.onnx"]), decoder=_pick(d, ["*decoder*.onnx"]),
                   tokens=_pick(d, ["*tokens*.txt"]))
    elif family == "piper":
        out.update(model=_pick(d, ["*.onnx"]), tokens=_pick(d, ["tokens.txt"]))
        out["data_dir"] = d / "espeak-ng-data" if (d / "espeak-ng-data").is_dir() else None
    elif family == "kokoro":
        out.update(model=_pick(d, ["model*.onnx", "*.onnx"]), voices=_pick(d, ["voices.bin"]),
                   tokens=_pick(d, ["tokens.txt"]))
        out["data_dir"] = d / "espeak-ng-data" if (d / "espeak-ng-data").is_dir() else None
    else:
        raise ModelError(f"unknown model family {family}")
    missing = [k for k, v in out.items() if v is None]
    if missing:
        raise ModelError(f"model in {d.name} is missing files: {', '.join(missing)}")
    return {k: str(v) for k, v in out.items()}
