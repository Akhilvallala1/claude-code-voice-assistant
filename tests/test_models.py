from __future__ import annotations

import hashlib
import http.server
import io
import tarfile
import threading
from pathlib import Path

import pytest

from claude_code_voice_assistant.models import (
    DEFAULT_STT,
    DEFAULT_TTS,
    DEFAULT_VAD,
    REGISTRY,
    ModelError,
    ModelManager,
    ModelSpec,
    find_files,
)


def make_tar(top: str, files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name, data in files.items():
            ti = tarfile.TarInfo(f"{top}/{name}")
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "srv"
    root.mkdir()

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, *a):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def spec_for(url: str, data: bytes, archive=True, sha=True, dir_name="m-dir", size=None) -> ModelSpec:
    return ModelSpec("m", "stt", "whisper", url, size if size is not None else len(data),
                     hashlib.sha256(data).hexdigest() if sha else None, archive, dir_name)


def test_download_extract_with_local_http_server(server, tmp_path):
    root, base = server
    data = make_tar("m-dir", {"tiny-encoder.int8.onnx": b"e", "tiny-decoder.int8.onnx": b"d",
                              "tiny-tokens.txt": b"t", "tiny-encoder.onnx": b"E"})
    (root / "m.tar.bz2").write_bytes(data)
    spec = spec_for(f"{base}/m.tar.bz2", data)
    mm = ModelManager(tmp_path / "models", registry={"m": spec})
    progress = []
    p = mm.ensure("m", progress=lambda d, t: progress.append((d, t)))
    assert p == tmp_path / "models" / "m-dir" and mm.is_present("m")
    assert progress[-1] == (len(data), len(data))
    files = find_files("whisper", p)
    assert files["encoder"].endswith("tiny-encoder.int8.onnx")
    assert [x.name for x in (tmp_path / "models").iterdir()] == ["m-dir"]  # no temp leftovers
    # second call is a no-op (no network)
    mm.opener = lambda url: (_ for _ in ()).throw(AssertionError("should not download"))
    assert mm.ensure("m") == p


class FakeResp(io.BytesIO):
    def __init__(self, data: bytes, headers: dict | None = None):
        super().__init__(data)
        self.headers = headers or {}


def test_checksum_failure_leaves_nothing(tmp_path):
    data = make_tar("m-dir", {"a": b"1"})
    spec = spec_for("x://m", data)
    bad = bytearray(data)
    bad[-1] ^= 0xFF
    mm = ModelManager(tmp_path, opener=lambda u: FakeResp(bytes(bad)), registry={"m": spec})
    with pytest.raises(ModelError, match="sha256 mismatch"):
        mm.ensure("m", quiet=True)
    assert list(tmp_path.iterdir()) == []
    assert not mm.is_present("m")


def test_size_mismatch(tmp_path):
    data = b"x" * 10
    spec = spec_for("x://m", data, archive=False, dir_name="m.onnx", size=20, sha=False)
    mm = ModelManager(tmp_path, opener=lambda u: FakeResp(data), registry={"m": spec})
    with pytest.raises(ModelError, match="size mismatch"):
        mm.ensure("m", quiet=True)
    mm.opener = lambda u: FakeResp(data, {"Content-Length": "99"})
    with pytest.raises(ModelError, match="unexpected size"):
        mm.ensure("m", quiet=True)


def test_single_file_model(tmp_path):
    data = b"onnxbytes"
    spec = spec_for("x://v", data, archive=False, dir_name="vad.onnx")
    mm = ModelManager(tmp_path, opener=lambda u: FakeResp(data), registry={"m": spec})
    p = mm.ensure("m", quiet=True)
    assert p.read_bytes() == data and mm.is_present("m")


def test_corrupt_archive(tmp_path):
    data = b"not a tarball"
    spec = spec_for("x://m", data)
    mm = ModelManager(tmp_path, opener=lambda u: FakeResp(data), registry={"m": spec})
    with pytest.raises(ModelError, match="corrupt"):
        mm.ensure("m", quiet=True)
    assert list(tmp_path.iterdir()) == []


def test_unsafe_archive_rejected(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        ti = tarfile.TarInfo("../evil.txt")
        ti.size = 1
        tar.addfile(ti, io.BytesIO(b"x"))
    data = buf.getvalue()
    spec = spec_for("x://m", data)
    mm = ModelManager(tmp_path / "models", opener=lambda u: FakeResp(data), registry={"m": spec})
    with pytest.raises(ModelError, match="unsafe"):
        mm.ensure("m", quiet=True)
    assert not (tmp_path / "evil.txt").exists()


def test_network_error(tmp_path):
    def boom(url):
        raise OSError("no network")

    spec = spec_for("x://m", b"x")
    with pytest.raises(ModelError, match="download failed"):
        ModelManager(tmp_path, opener=boom, registry={"m": spec}).ensure("m", quiet=True)


def test_unknown_model(tmp_path):
    with pytest.raises(ModelError, match="unknown model"):
        ModelManager(tmp_path).spec("nope")


def test_env_model_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("CCVA_MODEL_DIR", str(tmp_path / "x"))
    assert ModelManager().root == tmp_path / "x"


def test_registry_sanity():
    assert {DEFAULT_VAD, DEFAULT_STT, DEFAULT_TTS} <= set(REGISTRY)
    for s in REGISTRY.values():
        assert s.url.startswith("https://github.com/k2-fsa/sherpa-onnx/releases/download/")
        assert s.size > 100_000
        assert s.sha256 is None or len(s.sha256) == 64
        assert s.url.endswith(".tar.bz2") == s.archive
        if s.archive:
            assert s.url.rsplit("/", 1)[1] == s.dir_name + ".tar.bz2"


def _touch(d: Path, names):
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        if n.endswith("/"):
            (d / n).mkdir()
        else:
            (d / n).write_text("x")


def test_find_files_layouts(tmp_path):
    _touch(tmp_path / "mv2", ["encoder_model.ort", "decoder_model_merged.ort", "tokens.txt"])
    f = find_files("moonshine", tmp_path / "mv2")
    assert set(f) == {"encoder", "decoder", "tokens"}
    _touch(tmp_path / "mv1", ["preprocess.onnx", "encode.int8.onnx", "uncached_decode.int8.onnx",
                              "cached_decode.int8.onnx", "tokens.txt"])
    f = find_files("moonshine", tmp_path / "mv1")
    assert f["cached_decoder"].endswith("cached_decode.int8.onnx") and "uncached" not in f["cached_decoder"]
    _touch(tmp_path / "piper", ["en_US-lessac-medium.onnx", "tokens.txt", "espeak-ng-data/"])
    assert set(find_files("piper", tmp_path / "piper")) == {"model", "tokens", "data_dir"}
    _touch(tmp_path / "kok", ["model.int8.onnx", "voices.bin", "tokens.txt", "espeak-ng-data/"])
    assert find_files("kokoro", tmp_path / "kok")["model"].endswith("model.int8.onnx")
    with pytest.raises(ModelError, match="missing"):
        find_files("kokoro", tmp_path / "piper")
