"""VAD, STT and TTS engines (sherpa-onnx) plus fakes."""

from __future__ import annotations

from pathlib import Path

from ..models import ModelManager, find_files
from .stt import STT, ChunkedSTT, FakeSTT, SherpaStreamingSTT, SherpaSTT
from .tts import TTS, FakeTTS, SherpaTTS
from .vad import VAD, EnergyVAD, FakeVAD, ScriptedVAD, SherpaVAD

__all__ = ["STT", "ChunkedSTT", "TTS", "VAD", "EnergyVAD", "FakeSTT", "FakeTTS", "FakeVAD", "ScriptedVAD", "SherpaSTT", "SherpaStreamingSTT",
           "SherpaTTS", "SherpaVAD", "build_engines", "make_stt", "resolve_provider"]


def resolve_provider(provider: str) -> str:
    """auto -> cuda if onnxruntime/sherpa CUDA is usable, else cpu."""
    if provider in ("cpu", "cuda"):
        return provider
    try:
        import onnxruntime as ort  # optional; not a dependency

        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
    except Exception:
        pass
    try:
        import sherpa_onnx

        if "cuda" in getattr(sherpa_onnx, "__version__", ""):
            return "cuda"
    except Exception:
        pass
    return "cpu"


def build_engines(cfg, mm: ModelManager | None = None, log=print):
    """Create (vad, stt, tts) from config, downloading models on first use."""
    mm = mm or ModelManager(Path(cfg.model_dir) if cfg.model_dir else None)
    prov = resolve_provider(cfg.provider)
    vspec = mm.spec(cfg.vad_model)
    vad = SherpaVAD(str(mm.ensure(vspec.id)), family=vspec.family, threshold=cfg.vad_threshold, provider=prov)
    sspec = mm.spec(cfg.stt_model)
    stt = make_stt(sspec.family, find_files(sspec.family, mm.ensure(sspec.id)), provider=prov,
                   num_threads=cfg.num_threads)
    tspec = mm.spec(cfg.tts_model)
    tts = SherpaTTS(tspec.family, find_files(tspec.family, mm.ensure(tspec.id)), provider=prov,
                    num_threads=cfg.num_threads, speed=cfg.tts_speed, sid=cfg.tts_speaker)
    log(f"engines: vad={vspec.id} stt={sspec.id} tts={tspec.id} provider={prov}")
    return vad, stt, tts


def make_stt(family: str, files: dict[str, str], provider: str = "cpu", num_threads: int = 2):
    if family == "zipformer-streaming":
        return SherpaStreamingSTT(files, provider=provider, num_threads=num_threads)
    # Offline models fail on long inputs (moonshine returns "" from about 10 s): transcribe in pieces.
    max_s = 8.0 if family == "moonshine" else 20.0
    return ChunkedSTT(SherpaSTT(family, files, provider=provider, num_threads=num_threads), max_chunk_s=max_s)
