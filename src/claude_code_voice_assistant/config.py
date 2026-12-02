"""Configuration: CLI flags > CCVA_* env vars > TOML config file > defaults."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

# Supported interpreters: min inclusive, max exclusive. Must match requires-python in
# pyproject.toml (checked by tests). sherpa-onnx 1.x has no cp315 wheel, so 3.15+
# falls back to a source build that needs cmake.
PYTHON_MIN = (3, 10)
PYTHON_MAX = (3, 15)


def python_supported(version: tuple[int, ...]) -> bool:
    return PYTHON_MIN <= tuple(version[:2]) < PYTHON_MAX


PERMISSION_MODES = ("default", "acceptEdits", "plan", "bypassPermissions", "dontAsk", "auto")


@dataclass
class Config:
    # brain
    brain: str = "sdk"
    cwd: str | None = None
    permission_mode: str = "plan"
    model: str | None = None
    allowed_tools: list[str] = field(default_factory=list)
    disallowed_tools: list[str] = field(default_factory=list)
    resume: str | None = None
    continue_session: bool = False
    claude_cli: str = "claude"
    speak_position: str = "end"
    # speech engines
    provider: str = "auto"
    model_dir: str | None = None
    vad_model: str = "silero-vad"
    stt_model: str = "moonshine-base-en"
    tts_model: str = "piper-lessac-medium"
    tts_speed: float = 1.0
    tts_speaker: int = 0
    num_threads: int = 4
    vad_threshold: float = 0.5
    # turn taking
    endpoint_ms: int = 600  # natural mid-sentence pauses must not split a turn
    min_speech_ms: int | None = None  # None: 450 with --headphones, else 300
    barge_in_ms: int | None = None  # None: 500 with --headphones, else 300
    barge_in_grace_ms: int = 1000
    silence_timeout_s: float = 300.0
    end_phrases: list[str] = field(default_factory=lambda: ["end talk", "stop talking", "goodbye"])
    push_to_talk: bool = False
    # audio
    headphones: bool = False
    force_headphones: bool = False  # keep AEC off even on built-in speakers
    aec_delay_ms: int | None = None  # None = use measured device latency
    aec_ref_offset_ms: float = 0.0
    input_device: str | None = None
    output_device: str | None = None
    # speech output
    tool_status: bool = False  # spoken tool announcements (always shown on screen)
    tool_status_interval_s: float = 4.0
    max_backup_sentences: int = 2
    max_sentence_chars: int = 220
    first_clause_chars: int = 40
    # diagnostics / test modes
    latency: bool = False
    latency_log: str | None = None
    text: bool = False
    wav: str | None = None
    out_wav: str | None = None
    fake: bool = False
    quiet: bool = False
    keep_audio: bool = False  # keep the temp reply.wav of --text/--wav runs
    debug_log: str | None = None  # timings/state only, mode 0600
    log_content: bool = False  # include transcripts/replies in the latency log
    # safety
    project_settings: bool = False  # load .claude/settings*.json of the project (hooks run!)
    confirm_tools: bool = True  # outside plan mode: spoken "yes, do it" before Bash/Write/Edit
    i_understand_voice_risk: bool = False  # required for bypassPermissions from voice
    allow_unsafe_mode_from_talk: bool = False  # non-plan modes when launched from Claude Code (/talk)
    spoken_commands: bool = True
    allow_network_tools: bool = False  # R3-02: WebFetch/WebSearch/mcp__* without a spoken confirmation
    deny_network_tools: bool = False  # R3-02: forced on for from-talk (/talk)


ENV_PREFIX = "CCVA_"
LIST_FIELDS = {f.name for f in fields(Config) if f.name in ("allowed_tools", "disallowed_tools", "end_phrases")}


def default_config_path() -> Path:
    env = os.environ.get("CCVA_CONFIG")
    if env:
        return Path(env).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".config"
    return root / "claude-code-voice-assistant" / "config.toml"


def _field_types() -> dict[str, str]:
    return {f.name: str(f.type) for f in fields(Config)}


def coerce(name: str, value: Any) -> Any:
    t = _field_types()[name]
    if value is None:
        return None
    if name in LIST_FIELDS:
        if isinstance(value, str):
            sep = "," if name != "end_phrases" else ("|" if "|" in value else ",")
            return [v.strip() for v in value.split(sep) if v.strip()]
        return [str(v) for v in value]
    if t.startswith("bool"):
        if isinstance(value, bool):
            return value
        s = str(value).strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(f"{name}: expected a boolean, got {value!r}")
    if t.startswith("int"):
        if isinstance(value, str) and value.strip().lower() in ("", "none", "auto"):
            return None
        return int(value)
    if t.startswith("float"):
        return float(value)
    return str(value)


def env_overrides(env: dict[str, str] | None = None) -> dict[str, Any]:
    env = dict(os.environ if env is None else env)
    out: dict[str, Any] = {}
    for f in fields(Config):
        key = ENV_PREFIX + f.name.upper()
        if key in env:
            out[f.name] = coerce(f.name, env[key])
    return out


def file_overrides(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    known = {f.name for f in fields(Config)}
    out: dict[str, Any] = {}
    for k, v in data.items():
        k2 = k.replace("-", "_")
        if k2 in known:
            out[k2] = coerce(k2, v)
        else:
            raise ValueError(f"unknown config key {k!r} in {path}")
    return out


def load_config(cli: dict[str, Any] | None = None, env: dict[str, str] | None = None,
                config_path: Path | None = None, use_file: bool = True) -> Config:
    cfg = Config()
    layers: list[dict[str, Any]] = []
    if use_file:
        layers.append(file_overrides(config_path if config_path is not None else default_config_path()))
    layers.append(env_overrides(env))
    layers.append({k: v for k, v in (cli or {}).items() if v is not None})
    for layer in layers:
        for k, v in layer.items():
            setattr(cfg, k, v)
    validate(cfg)
    return cfg


def turn_timing(cfg: Config) -> tuple[int, int]:
    """Effective (min_speech_ms, barge_in_ms): headphones mode uses stricter gates."""
    ms = cfg.min_speech_ms if cfg.min_speech_ms is not None else (450 if cfg.headphones else 300)
    bi = cfg.barge_in_ms if cfg.barge_in_ms is not None else (500 if cfg.headphones else 300)
    return ms, bi


def validate(cfg: Config) -> None:
    if cfg.permission_mode not in PERMISSION_MODES:
        raise ValueError(f"permission_mode must be one of {', '.join(PERMISSION_MODES)}")
    if cfg.brain not in ("sdk", "cli", "fake"):
        raise ValueError("brain must be sdk, cli or fake")
    if cfg.provider not in ("auto", "cpu", "cuda"):
        raise ValueError("provider must be auto, cpu or cuda")
    if cfg.speak_position not in ("end", "start"):
        raise ValueError("speak_position must be end or start")
    if cfg.resume and cfg.continue_session:
        raise ValueError("--resume and --continue are mutually exclusive")
