"""claude-talk command line interface."""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any

from . import __version__
from .brain.base import FROM_TALK_DISALLOWED_TOOLS
from .config import PERMISSION_MODES, Config, load_config, turn_timing
from .models import REGISTRY, ModelError, ModelManager, cache_dir

SUBCOMMANDS = ("talk", "from-talk", "models", "devices", "doctor", "install-command", "bench")

ABOUT = """\
claude-talk: a hands-free, two-way SPOKEN assistant for Claude Code. You talk, Claude Code
answers out loud, and you can interrupt it mid-sentence (barge-in). Speech recognition, voice
activity detection and speech synthesis run locally (sherpa-onnx); the brain is your normal
Claude Code subscription via the Claude Agent SDK. This is NOT Claude Code's built-in /voice
dictation feature.

Running `claude-talk` with no subcommand is the same as `claude-talk talk` (the /talk entry).
"""

PERMISSION_HELP = (
    "Claude Code permission mode (default: plan = read-only, Claude can look but not change anything). "
    "acceptEdits lets Claude EDIT FILES from voice requests without asking; bypassPermissions lets it "
    "edit files AND RUN ANY COMMAND without asking. Speech recognition can mishear you, so only use "
    "those in a disposable checkout or with version control."
)


def _talk_args(p: argparse.ArgumentParser) -> None:
    def T() -> dict[str, Any]:
        return {"action": "store_const", "const": True, "default": None}

    g = p.add_argument_group("Claude Code (brain)")
    g.add_argument("--cwd", help="working directory for Claude Code (default: current directory)")
    g.add_argument("--permission-mode", choices=PERMISSION_MODES, help=PERMISSION_HELP)
    g.add_argument("--model", help="Claude model alias or name (default: Claude Code's default)")
    g.add_argument("--allowed-tools", type=_csv, help="comma separated tools to allow, e.g. Read,Grep,Glob")
    g.add_argument("--disallowed-tools", type=_csv, help="comma separated tools to forbid, e.g. Bash,WebFetch")
    g.add_argument("--resume", metavar="SESSION_ID", help="attach to an existing Claude Code session by id")
    g.add_argument("--continue", dest="continue_session", **T(),
                   help="continue the most recent Claude Code session in --cwd")
    g.add_argument("--brain", choices=("sdk", "cli"), help="sdk = Claude Agent SDK (default); cli = `claude -p` stream-json fallback")
    g.add_argument("--claude-cli", metavar="PATH", help="claude executable for --brain cli (default: claude)")
    g.add_argument("--project-settings", **T(),
                   help="also load the project's .claude/settings.json and settings.local.json. WARNING: their "
                   "hooks run shell commands on every prompt, even in plan mode; only for repos you trust "
                   "(default: user settings only)")
    g.add_argument("--no-confirm-tools", dest="confirm_tools", action="store_const", const=False, default=None,
                   help="outside plan mode, do NOT ask for a spoken 'yes, do it' before Bash/Write/Edit (default: ask)")
    g.add_argument("--allow-network-tools", **T(),
                   help="let Claude use WebFetch, WebSearch and MCP tools WITHOUT a spoken 'yes, do it' "
                   "(default: ask, even in plan mode; they can send file contents off the machine). "
                   "Refused inside Claude Code")
    g.add_argument("--i-understand-voice-risk", **T(),
                   help="required for --permission-mode bypassPermissions from voice")
    g.add_argument("--allow-unsafe-mode-from-talk", **T(),
                   help="allow a non-plan permission mode when started from inside Claude Code (/talk)")
    g.add_argument("--no-spoken-commands", dest="spoken_commands", action="store_const", const=False, default=None,
                   help="do not map 'run code review' etc. to slash commands")
    g.add_argument("--speak-position", choices=("end", "start"),
                   help="where Claude puts its <spoken> summary: end (default) or start (lower latency on long replies)")

    g = p.add_argument_group("speech engines (local, sherpa-onnx)")
    g.add_argument("--provider", choices=("auto", "cpu", "cuda"), help="onnxruntime provider (default: auto)")
    g.add_argument("--model-dir", help="model cache directory (default: ~/.cache/claude-code-voice-assistant/models, env CCVA_MODEL_DIR)")
    ids = lambda k: ", ".join(s.id for s in REGISTRY.values() if s.kind == k)  # noqa: E731
    g.add_argument("--stt-model", "--stt", dest="stt_model", help=f"speech-to-text model: {ids('stt')}")
    g.add_argument("--tts-model", "--tts", dest="tts_model", help=f"text-to-speech voice: {ids('tts')}")
    g.add_argument("--vad-model", help=f"voice activity detector: {ids('vad')}")
    g.add_argument("--tts-speed", type=float, help="speech rate multiplier (default 1.0)")
    g.add_argument("--tts-speaker", type=int, help="speaker id for multi-speaker voices (default 0)")
    g.add_argument("--threads", dest="num_threads", type=int, help="threads per model (default 4)")
    g.add_argument("--vad-threshold", type=float, help="speech probability threshold (default 0.5)")

    g = p.add_argument_group("turn taking and barge-in")
    g.add_argument("--endpoint-ms", type=int, help="silence that ends your utterance (default 600)")
    g.add_argument("--min-speech-ms", type=int, help="speech needed to start an utterance (default 300, 450 with --headphones)")
    g.add_argument("--barge-in-ms", type=int, help="sustained speech that pauses Claude for a barge-in check (default 300, 500 with --headphones); "
                   "Claude is only interrupted if the words are a real request, not a filler like 'okay'")
    g.add_argument("--barge-in-grace-ms", type=int, help="ignore barge-in during the first part of each reply (default 1000)")
    g.add_argument("--silence-timeout", dest="silence_timeout_s", type=float,
                   help="end the session after this many seconds of silence (default 300, 0 = never)")
    g.add_argument("--end-phrase", dest="end_phrases", action="append",
                   help="spoken phrase that ends the session (repeatable; default: end talk, stop talking, goodbye)")
    g.add_argument("--push-to-talk", **T(), help="press Enter to start talking and Enter again to stop (instead of hands-free)")

    g = p.add_argument_group("audio")
    g.add_argument("--headphones", "--no-aec", dest="headphones", **T(),
                   help="skip echo cancellation (use with headphones); if the output looks like the laptop's "
                   "built-in speakers, AEC is turned back on with a warning")
    g.add_argument("--force-headphones", **T(),
                   help="with --headphones: keep AEC off even if the output looks like built-in speakers")
    g.add_argument("--aec-delay-ms", type=int, help="playback->mic delay hint for AEC (default: measured device latency)")
    g.add_argument("--aec-ref-offset-ms", type=float, help="extra delay applied to the AEC reference signal (default 0)")
    g.add_argument("--input-device", help="input device index or name (see `claude-talk devices`)")
    g.add_argument("--output-device", help="output device index or name")
    g.add_argument("--first-clause-chars", type=int,
                   help="start speaking the first clause (at , ; :) once it has this many characters (default 40, 0 = whole sentence)")
    g.add_argument("--tool-status", dest="tool_status", action="store_const", const=True, default=None,
                   help="also SPEAK short status lines while Claude uses tools (default: off; [tool: X] is always shown on screen)")
    g.add_argument("--no-tool-status", dest="tool_status", action="store_const", const=False, default=None,
                   help="do not speak tool status lines (default)")

    g = p.add_argument_group("diagnostics and headless test modes")
    g.add_argument("--latency", **T(), help="print a per-turn latency breakdown (also logged as JSONL in the cache dir: "
                   "timings only, file mode 0600, rotated at 5 MB)")
    g.add_argument("--latency-log", help="JSONL latency log path (timings only unless --log-content)")
    g.add_argument("--log-content", **T(), help="also write transcripts, replies and spoken text to the latency log "
                   "(privacy: these may contain file contents or secrets)")
    g.add_argument("--debug-log", metavar="FILE", help="JSONL debug event log: state transitions, brain message types, "
                   "interrupts, playback heartbeat, watchdog dumps (timings only, mode 0600)")
    g.add_argument("--keep-audio", **T(), help="keep the temporary reply.wav of --text/--wav runs")
    g.add_argument("--text", **T(), help="type messages instead of speaking (no microphone needed)")
    g.add_argument("--wav", metavar="FILE.wav", help="use a wav file as the microphone, exit after the reply")
    g.add_argument("--out-wav", metavar="FILE.wav", help="write spoken audio to a wav instead of the speakers")
    g.add_argument("--fake", **T(), help="dry run with fake brain/STT/TTS/VAD (no models, no Claude)")
    g.add_argument("--quiet", **T(), help="less console output")
    g.add_argument("--config", type=Path, help="TOML config file (default: ~/.config/claude-code-voice-assistant/config.toml)")
    g.add_argument("--no-config", action="store_true", help="ignore the config file")


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def build_parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    p = argparse.ArgumentParser(prog="claude-talk", description=ABOUT,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"claude-talk {__version__}")
    sub = p.add_subparsers(dest="command", metavar="{talk,from-talk,models,devices,doctor,install-command,bench}")
    subs: dict[str, argparse.ArgumentParser] = {}
    ft = sub.add_parser("from-talk", help="the /talk entry: `from-talk --cwd DIR` only; plan mode, fixed safe settings")
    ft.add_argument("--cwd", required=True)
    subs["from-talk"] = ft

    t = sub.add_parser("talk", help="start a spoken session (default)", description=ABOUT,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    _talk_args(t)
    subs["talk"] = t

    m = sub.add_parser("models", help="list or pre-fetch speech models")
    m.add_argument("action", nargs="?", choices=("list", "fetch"), default="list")
    m.add_argument("ids", nargs="*", help="model ids to fetch (default: the configured VAD, STT and TTS)")
    m.add_argument("--all", action="store_true", help="fetch every known model")
    m.add_argument("--model-dir", help="model cache directory")
    subs["models"] = m

    subs["devices"] = sub.add_parser("devices", help="list audio input/output devices")

    d = sub.add_parser("doctor", help="check the environment (audio, models, AEC, Claude auth)")
    d.add_argument("--model-dir", help="model cache directory")
    subs["doctor"] = d

    ic = sub.add_parser("install-command", help="install the /talk slash command for Claude Code")
    grp = ic.add_mutually_exclusive_group()
    grp.add_argument("--user", action="store_true", help="install to ~/.claude/commands/talk.md (default)")
    grp.add_argument("--project", action="store_true", help="install to ./.claude/commands/talk.md")
    ic.add_argument("--force", action="store_true", help="overwrite an existing different file")
    ic.add_argument("--dest", type=Path, help=argparse.SUPPRESS)
    subs["install-command"] = ic

    b = sub.add_parser("bench", help="benchmark local STT/TTS models on this machine (accuracy and latency)")
    b.add_argument("--stt", dest="bench_stt", type=_csv, help="STT model ids (default: all; 'none' to skip)")
    b.add_argument("--tts", dest="bench_tts", type=_csv, help="TTS model ids (default: all; 'none' to skip)")
    b.add_argument("--threads", type=int, default=2, help="threads per model (default 2)")
    b.add_argument("--repeats", type=int, default=3, help="decodes per utterance (default 3)")
    b.add_argument("--json", dest="json_out", help="write full results as JSON")
    b.add_argument("--model-dir", help="model cache directory")
    subs["bench"] = b
    return p, subs


def normalize_argv(argv: list[str]) -> list[str]:
    """Insert the default `talk` subcommand when none is given."""
    if not argv:
        return ["talk"]
    if argv[0] in ("-h", "--help", "--version"):
        return argv
    if argv[0] in SUBCOMMANDS:
        return argv
    return ["talk", *argv]


def parse(argv: list[str]) -> argparse.Namespace:
    p, subs = build_parser()
    argv = normalize_argv(argv)
    if argv and argv[0] in ("-h", "--help"):
        p.print_help()
        print("\n" + "=" * 78 + "\nOptions for `claude-talk talk` (also accepted without the subcommand):\n")
        subs["talk"].print_help()
        raise SystemExit(0)
    return p.parse_args(argv)


TALK_KEYS = {
    "cwd", "permission_mode", "model", "allowed_tools", "disallowed_tools", "resume", "continue_session", "brain",
    "claude_cli", "speak_position", "provider", "model_dir", "stt_model", "tts_model", "vad_model", "tts_speed",
    "tts_speaker", "num_threads", "vad_threshold", "endpoint_ms", "min_speech_ms", "barge_in_ms", "barge_in_grace_ms",
    "silence_timeout_s", "end_phrases", "push_to_talk", "headphones", "force_headphones", "aec_delay_ms", "aec_ref_offset_ms",
    "input_device", "output_device", "tool_status", "first_clause_chars", "latency", "latency_log", "text", "wav", "out_wav", "fake", "quiet",
    "keep_audio", "debug_log", "log_content", "project_settings", "confirm_tools", "i_understand_voice_risk",
    "allow_unsafe_mode_from_talk", "spoken_commands", "allow_network_tools",
}


def config_from_args(ns: argparse.Namespace, env: dict[str, str] | None = None) -> Config:
    cli = {k: getattr(ns, k) for k in TALK_KEYS if hasattr(ns, k)}
    return load_config(cli, env=env, config_path=getattr(ns, "config", None),
                       use_file=not getattr(ns, "no_config", False))


# ---------------------------------------------------------------------------
def parse_from_talk(argv: list[str]) -> str:
    """``from-talk --cwd DIR`` and nothing else (CT-11/NF-06): the /talk entry point. Claude Code's
    allowed-tools rule is a prefix match, so THIS parser is the guarantee that no extra flag
    (--project-settings, --no-confirm-tools, a permission mode, ...) can ride along.
    Returns DIR or raises ValueError with a one-line reason."""
    if len(argv) == 1 and argv[0].startswith("--cwd=") and len(argv[0]) > len("--cwd="):
        return argv[0][len("--cwd="):]
    if len(argv) == 2 and argv[0] == "--cwd" and argv[1] and not argv[1].startswith("-"):
        return argv[1]
    extra = [a for a in argv if a != "--cwd"][1:] if argv[:1] == ["--cwd"] else argv
    raise ValueError("from-talk accepts exactly `--cwd DIR` and nothing else"
                     + (f" (refused: {' '.join(extra)[:120]})" if extra else ""))


# R3-07: the ONLY fields that the config file / CCVA_* env may change for /talk (from-talk).
# Everything else (logging, audio capture, brain, paths, safety) is fixed to the defaults below.
FROM_TALK_CONFIG_FIELDS = ("model", "tts_speed", "tts_speaker", "tts_model", "stt_model", "spoken_commands",
                           "input_device", "output_device")


def from_talk_config(cwd: str, env: dict[str, str] | None = None) -> Config:
    """Hardcoded safe settings for /talk: plan mode, user settings only, tool confirmation on,
    no bypass acknowledgements, continue the last conversation in ``cwd``. Only
    ``FROM_TALK_CONFIG_FIELDS`` are taken from the config file / env (R3-07)."""
    user = load_config({}, env=env)
    cfg = Config(cwd=cwd, continue_session=True)
    for name in FROM_TALK_CONFIG_FIELDS:
        setattr(cfg, name, getattr(user, name))
    cfg.permission_mode = "plan"
    cfg.project_settings = False
    cfg.confirm_tools = True
    cfg.allow_unsafe_mode_from_talk = False
    cfg.i_understand_voice_risk = False
    cfg.allowed_tools = []
    cfg.disallowed_tools = list(FROM_TALK_DISALLOWED_TOOLS)  # R3-02: no web access from /talk
    cfg.deny_network_tools = True  # ... and MCP / any network tool is denied by the hook
    cfg.allow_network_tools = False
    cfg.resume = None
    cfg.brain = "sdk"
    cfg.fake = False
    cfg.text = False
    cfg.wav = None
    cfg.log_content = False
    cfg.latency = False
    cfg.latency_log = None
    cfg.keep_audio = False
    cfg.debug_log = None
    return cfg


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["from-talk"]:
        try:
            cwd = parse_from_talk(argv[1:])
        except ValueError as e:
            print(f"claude-talk: error: {e}", file=sys.stderr)
            return 2
        warn_stale_commands(cwd)
        try:
            return cmd_talk(from_talk_config(cwd))
        except (ValueError, ModelError, AudioSetupError) as e:
            print(f"claude-talk: error: {e}", file=sys.stderr)
            return 2
    ns = parse(argv)
    if ns.command == "talk" and os.environ.get("CLAUDECODE"):
        # R3-01: inside Claude Code only the fixed `from-talk --cwd DIR` entry is allowed
        print("claude-talk: error: `claude-talk talk` is refused inside Claude Code (CLAUDECODE is set); "
              "use `claude-talk from-talk --cwd <dir>` (or run `claude-talk talk` in your own terminal)",
              file=sys.stderr)
        return 2
    try:
        if ns.command == "talk":
            warn_stale_commands(getattr(ns, "cwd", None))
            return cmd_talk(config_from_args(ns))
        if ns.command == "models":
            return cmd_models(ns)
        if ns.command == "devices":
            return cmd_devices()
        if ns.command == "doctor":
            return cmd_doctor(ns)
        if ns.command == "install-command":
            return cmd_install_command(ns)
        if ns.command == "bench":
            from . import bench

            bench.run(ns.bench_stt, ns.bench_tts, ns.threads, ns.model_dir, ns.json_out, ns.repeats)
            return 0
    except (ValueError, ModelError) as e:
        print(f"claude-talk: error: {e}", file=sys.stderr)
        return 2
    except AudioSetupError as e:
        print(f"claude-talk: error: {e}", file=sys.stderr)
        return 2
    return 0


class AudioSetupError(RuntimeError):
    """Missing PortAudio, unreadable wav, AEC backend failure: one line, exit 2, no traceback."""


def _audio_error(e: BaseException, cfg: Config) -> AudioSetupError:
    import wave

    msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    if isinstance(e, FileNotFoundError) and cfg.wav:
        return AudioSetupError(f"wav file not found: {cfg.wav}")
    if isinstance(e, (wave.Error, EOFError)) or (cfg.wav and isinstance(e, ValueError)):
        return AudioSetupError(f"not a readable wav file: {cfg.wav} ({msg})")
    if "portaudio" in msg.lower():
        return AudioSetupError(f"PortAudio not found ({msg}). Install it (macOS: brew install portaudio; "
                               "Debian/Ubuntu: sudo apt install libportaudio2), or use --text / --wav")
    return AudioSetupError(f"audio setup failed: {type(e).__name__}: {msg}")


# ---------------------------------------------------------------------------
def cmd_models(ns: argparse.Namespace) -> int:
    mm = ModelManager(Path(ns.model_dir).expanduser() if ns.model_dir else None)
    if ns.action == "list":
        print(f"model dir: {mm.root}")
        for spec, present in mm.list():
            mark = "yes" if present else "no "
            print(f"  [{mark}] {spec.id:22s} {spec.kind:3s} {spec.size / 1e6:7.1f} MB  {spec.description}")
        return 0
    if ns.all:
        ids = list(REGISTRY)
    elif ns.ids:
        ids = ns.ids
    else:
        cfg = load_config({}, use_file=True)
        ids = [cfg.vad_model, cfg.stt_model, cfg.tts_model]
    for mid in ids:
        p = mm.ensure(mid)
        print(f"ok  {mid} -> {p}")
    return 0


def cmd_devices() -> int:
    try:
        import sounddevice as sd
    except Exception as e:  # PortAudio missing
        print(f"sounddevice/PortAudio unavailable: {e}")
        return 1
    print(sd.query_devices())
    try:
        print(f"\ndefault input: {sd.default.device[0]}  default output: {sd.default.device[1]}")
    except Exception:
        pass
    return 0


def _doctor_lines(model_dir: str | None) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []

    def add(level: str, name: str, msg: str) -> None:
        out.append((level, name, msg))

    v = sys.version_info
    from .config import PYTHON_MAX, PYTHON_MIN, python_supported

    pv = f"{v.major}.{v.minor}.{v.micro}"
    if python_supported((v.major, v.minor)):
        add("ok", "python", pv)
    else:
        lo, hi = f"{PYTHON_MIN[0]}.{PYTHON_MIN[1]}", f"{PYTHON_MAX[0]}.{PYTHON_MAX[1] - 1}"
        add("FAIL", "python", f"{pv} is unsupported (supported: {lo} to {hi} inclusive). "
            "Reinstall with: pipx install --python python3.12 "
            "git+https://github.com/Akhilvallala1/claude-code-voice-assistant . "
            "A cmake or sherpa-onnx build error during install usually means an unsupported Python.")
    try:
        import sounddevice as sd

        add("ok", "sounddevice", f"{sd.__version__}, {sd.get_portaudio_version()[1]}")
        try:
            sd.query_devices(kind="input")
            add("ok", "input device", "default input available")
        except Exception as e:
            add("warn", "input device", f"none ({e}); use --text or --wav")
        try:
            info = sd.query_devices(kind="output")
            from .audio.io import is_builtin_speaker

            oname = str(info.get("name", "")) if isinstance(info, dict) else ""
            if oname and is_builtin_speaker(oname):
                add("warn", "output device", f"'{oname}' looks like built-in speakers: the mic will hear Claude; "
                    "keep AEC on (--headphones re-enables it here unless --force-headphones), or use headphones")
            else:
                add("ok", "output device", f"default output available{': ' + oname if oname else ''}")
        except Exception as e:
            add("warn", "output device", f"none ({e}); use --out-wav")
    except Exception as e:
        add("FAIL", "sounddevice", f"PortAudio not usable: {e} (live mic/speakers need it; --text/--wav/--out-wav still work)")
    try:
        import sherpa_onnx

        from .speech import resolve_provider

        add("ok", "sherpa-onnx", f"{sherpa_onnx.__version__}, provider auto -> {resolve_provider('auto')}")
    except Exception as e:
        add("FAIL", "sherpa-onnx", str(e))
    try:
        cfg = load_config({}, use_file=True)
    except Exception as e:
        add("FAIL", "config", str(e))
        cfg = Config()
    mm = ModelManager(Path(model_dir).expanduser() if model_dir else (Path(cfg.model_dir) if cfg.model_dir else None))
    for mid in (cfg.vad_model, cfg.stt_model, cfg.tts_model):
        try:
            present = mm.is_present(mid)
            add("ok" if present else "warn", f"model {mid}",
                "present" if present else "not downloaded yet (auto-downloads on first run, or `claude-talk models fetch`)")
        except ModelError as e:
            add("FAIL", f"model {mid}", str(e))
    from .audio.aec import aec_backend_available

    ok, msg = aec_backend_available()
    add("ok" if ok else "warn", "echo cancellation", msg if ok else msg + "; barge-in then needs headphones")
    try:
        import claude_agent_sdk

        add("ok", "claude-agent-sdk", getattr(claude_agent_sdk, "__version__", "installed"))
    except Exception as e:
        add("FAIL", "claude-agent-sdk", str(e))
    cli = shutil.which(cfg.claude_cli)
    if cli:
        try:
            ver = subprocess.run([cli, "--version"], capture_output=True, text=True, timeout=15).stdout.strip()
        except Exception as e:
            ver = f"version check failed: {e}"
        add("ok", "claude CLI", ver or "found")
    else:
        add("warn", "claude CLI", "not on PATH (the SDK brain uses its bundled CLI; --brain cli needs it)")
    has_token = bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
    creds = (Path.home() / ".claude" / ".credentials.json").exists()
    if has_token:
        add("ok", "claude auth", "CLAUDE_CODE_OAUTH_TOKEN is set (value not shown)")
    elif creds:
        add("ok", "claude auth", "Claude Code login credentials found")
    else:
        add("warn", "claude auth", "no token env var or stored login found (macOS keychain logins are not detected); "
            "run `claude` and log in, or `claude setup-token`")
    if os.environ.get("ANTHROPIC_API_KEY"):
        add("warn", "ANTHROPIC_API_KEY", "set: claude-talk removes it for the Claude session so your subscription is used")
    from .brain.base import find_project_claude_settings

    ps = find_project_claude_settings(cfg.cwd or os.getcwd())
    if ps.get("hooks") or ps.get("permissions"):
        what = (f"hooks {', '.join(ps['hooks'])}" if ps.get("hooks") else "") + (
            (" and " if ps.get("hooks") else "") + "permission rules" if ps.get("permissions") else "")
        add("ok" if not cfg.project_settings else "warn", "project settings",
            f"{', '.join(ps.get('files', []))} define {what}; "
            + ("LOADED (--project-settings): hooks run on every prompt, even in plan mode" if cfg.project_settings
               else "ignored by claude-talk (use --project-settings to load them)"))
    stale = stale_command_files(cfg.cwd)
    for f in stale:
        add("warn", "/talk command", stale_warning(f))
    pm = cfg.permission_mode
    add("ok" if pm in ("plan", "default") else "warn", "permission mode",
        pm + ("" if pm in ("plan", "default") else ": Claude may change files/run commands from voice requests"))
    return out


def cmd_doctor(ns: argparse.Namespace) -> int:
    lines = _doctor_lines(ns.model_dir)
    for level, name, msg in lines:
        print(f"[{level:4s}] {name}: {msg}")
    fails = sum(1 for lv, _, _ in lines if lv == "FAIL")
    print(f"\n{len(lines)} checks, {fails} failed, {sum(1 for lv, _, _ in lines if lv == 'warn')} warnings")
    return 1 if fails else 0


def command_source_text() -> str:
    return resources.files("claude_code_voice_assistant").joinpath("data/talk.md").read_text(encoding="utf-8")


def command_dirs(cwd: str | None = None) -> list[Path]:
    """Where Claude Code looks for /talk: the user dir (HOME-relative, so tests can redirect HOME),
    ./.claude/commands and <cwd>/.claude/commands."""
    out: list[Path] = []
    for d in (Path(os.path.expanduser("~")) / ".claude" / "commands", Path.cwd() / ".claude" / "commands",
              (Path(cwd).expanduser() / ".claude" / "commands") if cwd else None):
        if d is None:
            continue
        try:
            r = d.resolve()
        except OSError:
            r = d
        if r not in out:
            out.append(r)
    return out


def stale_command_files(cwd: str | None = None) -> list[Path]:
    """R3-01: installed talk.md files that differ from the packaged one (e.g. a 0.1.0-0.1.2 talk.md
    that pre-approves `claude-talk talk --cwd:*` or `claude-talk:*`)."""
    try:
        want = command_source_text()
    except OSError:
        return []
    stale = []
    for d in command_dirs(cwd):
        f = d / "talk.md"
        try:
            if f.is_file() and f.read_text(encoding="utf-8") != want:
                stale.append(f)
        except OSError:
            continue
    return stale


def stale_warning(f: Path) -> str:
    return (f"{f} differs from this claude-talk version's /talk command (it may pre-approve unsafe flags); "
            "update it with `claude-talk install-command --force`"
            + ("" if f.parent == command_dirs()[0] else " --project (run in that project)"))


def warn_stale_commands(cwd: str | None) -> None:
    for f in stale_command_files(cwd):
        print(f"[claude-talk] WARNING: {stale_warning(f)}", file=sys.stderr)


def cmd_install_command(ns: argparse.Namespace) -> int:
    if ns.dest is not None:
        dest_dir = ns.dest
    elif ns.project:
        dest_dir = Path.cwd() / ".claude" / "commands"
    else:
        dest_dir = Path.home() / ".claude" / "commands"
    dest = dest_dir / "talk.md"
    text = command_source_text()
    if dest.exists() and dest.read_text(encoding="utf-8") != text and not ns.force:
        print(f"{dest} exists and differs from this version's /talk command (an older talk.md may "
              "pre-approve unsafe flags). Not overwriting it; re-run with `claude-talk install-command --force` "
              "to replace it", file=sys.stderr)
        return 1
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".md.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dest)
    for f in stale_command_files():
        if f != dest.resolve():
            print(f"WARNING: {stale_warning(f)}", file=sys.stderr)
    print(f"installed /talk -> {dest}")
    print("In Claude Code, type /talk to start a spoken session.")
    return 0


# ---------------------------------------------------------------------------
def live_aec_enabled(cfg: Config, output_name: str | None) -> bool:
    """AEC on/off for a live session: --headphones disables it unless the output looks like the
    built-in speakers (warning on stderr; --force-headphones keeps it off)."""
    from .audio.io import headphones_aec_decision

    return headphones_aec_decision(bool(cfg.headphones), bool(cfg.force_headphones), output_name,
                                   warn=lambda m: print(f"[claude-talk] {m}", file=sys.stderr))


def build_session(cfg: Config) -> tuple[Any, Any]:
    """Construct (session, text_reader) from config. Heavy imports happen here."""
    from .audio.aec import ReferenceBuffer, make_echo_canceller
    from .audio.io import FileAudioIO, NullAudioIO, SoundDeviceAudioIO, output_device_name
    from .brain import BrainOptions, FakeBrain, make_brain
    from .brain.base import ConfirmGate
    from .prompts import spoken_system_prompt
    from .session import SessionOptions, VoiceSession
    from .speech import EnergyVAD, FakeSTT, FakeTTS, build_engines
    from .turn import TurnConfig

    log = (lambda *_a, **_k: None) if cfg.quiet else (lambda m: print(f"[claude-talk] {m}", file=sys.stderr))
    from .brain.base import custom_command_names

    shadowed: frozenset[str] = frozenset() if cfg.fake else custom_command_names(cfg.cwd or os.getcwd())  # R3-10
    plan = cfg.permission_mode == "plan"
    # R3-02: in plan mode the gate still asks before network tools (unless --allow-network-tools)
    confirm_on = bool(cfg.confirm_tools) and not cfg.fake and not (plan and cfg.allow_network_tools)
    brain: Any
    if cfg.fake:
        brain = FakeBrain(delay_s=0.05)
        vad, stt, tts = EnergyVAD(), FakeSTT(), FakeTTS(16000)
    else:
        bo = BrainOptions(cwd=cfg.cwd, permission_mode=cfg.permission_mode, model=cfg.model,
                          allowed_tools=cfg.allowed_tools, disallowed_tools=cfg.disallowed_tools, resume=cfg.resume,
                          continue_conversation=cfg.continue_session,
                          system_prompt_append=spoken_system_prompt(cfg.speak_position), claude_cli=cfg.claude_cli)
        if confirm_on:
            # NF-17: the hook exists at construction; the session binds it (unbound = deny)
            bo.pre_tool_confirm = ConfirmGate()
            bo.require_confirm = not plan
            bo.confirm_scope = "network" if plan else ("local" if cfg.allow_network_tools else "all")
        bo.deny_network = bool(cfg.deny_network_tools)
        if hasattr(bo, "project_settings"):
            bo.project_settings = bool(cfg.project_settings)
        if cfg.project_settings:
            from .brain.base import find_project_claude_settings


            ps = find_project_claude_settings(cfg.cwd or os.getcwd())
            if ps.get("hooks"):
                log(f"WARNING: --project-settings: this project defines hooks ({', '.join(ps['hooks'])}) in "
                    f"{', '.join(ps.get('files', []))}; they run shell commands on every prompt, even in plan mode.")
            elif ps.get("permissions"):
                log("note: --project-settings: the project's permission rules are loaded")
        brain = make_brain(cfg.brain, bo)
        if cfg.permission_mode in ("acceptEdits", "bypassPermissions", "dontAsk", "auto"):
            log(f"WARNING: permission mode {cfg.permission_mode}: Claude can change files"
                + (" and run commands" if cfg.permission_mode != "acceptEdits" else "")
                + " from voice requests without asking.")
        vad, stt, tts = build_engines(cfg, log=log)

    headless = cfg.text or cfg.wav is not None
    out_wav = cfg.out_wav
    if headless and out_wav is None:
        tmpd = tempfile.mkdtemp(prefix="claude-talk-")
        if not cfg.keep_audio:
            _TEMP_DIRS.append(tmpd)  # CT-17: removed at exit
        out_wav = str(Path(tmpd) / "reply.wav")
    reference = ReferenceBuffer(cfg.aec_ref_offset_ms)
    aec = None
    audio: Any
    try:
        if cfg.text:
            audio = NullAudioIO(tts.sample_rate, out_wav, reference)
        elif cfg.wav:
            audio = FileAudioIO(cfg.wav, tts.sample_rate, out_wav, reference)
        else:
            if out_wav:
                audio = NullAudioIO(tts.sample_rate, out_wav, reference)
            else:
                audio = SoundDeviceAudioIO(tts.sample_rate, reference, cfg.input_device, cfg.output_device)
    except (OSError, EOFError, ValueError) as e:
        raise _audio_error(e, cfg) from None
    except Exception as e:
        import wave

        if isinstance(e, wave.Error):
            raise _audio_error(e, cfg) from None
        raise
    if not cfg.text and not cfg.wav:
        want_aec = live_aec_enabled(cfg, None if out_wav else output_device_name(cfg.output_device))
        aec = make_echo_canceller(want_aec, cfg.aec_delay_ms or 0, warn=lambda m: None)
        if want_aec and not getattr(aec, "available", False) and not out_wav and not cfg.fake:
            # CT-01: speaker mode without AEC is a self-echo loop: refuse instead of degrading silently
            from .audio.aec import aec_backend_available

            _, why = aec_backend_available()
            hint = ("--headphones was set but the output looks like built-in speakers, so AEC is required. "
                    if cfg.headphones else "")
            raise AudioSetupError(f"echo cancellation is required in speaker mode but the backend is {why}. {hint}"
                                  "Install it (pip install 'livekit>=1,<2' in the claude-talk environment) or, "
                                  "if you really wear headphones, pass --headphones --force-headphones.")
    if headless:
        log(f"spoken audio -> {out_wav}")
    min_speech_ms, barge_in_ms = turn_timing(cfg)
    tc = TurnConfig(min_speech_ms=min_speech_ms, endpoint_ms=cfg.endpoint_ms, barge_in_ms=barge_in_ms,
                    barge_in_grace_ms=cfg.barge_in_grace_ms, silence_timeout_s=cfg.silence_timeout_s,
                    end_phrases=tuple(cfg.end_phrases), hands_free=not cfg.push_to_talk)
    lat_log = Path(cfg.latency_log) if cfg.latency_log else (cache_dir() / "latency.jsonl" if cfg.latency else None)
    so = SessionOptions(turn=tc, speak_position=cfg.speak_position, tool_status=cfg.tool_status,
                        tool_status_interval_s=cfg.tool_status_interval_s,
                        max_backup_sentences=cfg.max_backup_sentences, max_sentence_chars=cfg.max_sentence_chars,
                        first_clause_chars=cfg.first_clause_chars,
                        show_latency=cfg.latency, latency_log=lat_log, exit_after_reply=cfg.wav is not None,
                        quiet=cfg.quiet, log_content=bool(cfg.log_content),
                        debug_log=Path(cfg.debug_log).expanduser() if cfg.debug_log else None,
                        confirm_tools=confirm_on,
                        spoken_commands=bool(cfg.spoken_commands), shadowed_commands=shadowed)
    session = VoiceSession(brain, audio, vad, stt, tts, so, aec=aec, reference=reference)
    if cfg.aec_delay_ms is not None and aec is not None:
        aec.set_delay_ms(cfg.aec_delay_ms)

    reader = None
    if cfg.text:
        def reader() -> str | None:
            try:
                sys.stdout.write("\nYou> ")
                sys.stdout.flush()
                line = sys.stdin.readline()
            except (EOFError, KeyboardInterrupt):
                return None
            return line if line else None
    return session, reader


def _start_ptt_thread(session: Any, loop: asyncio.AbstractEventLoop) -> None:
    import threading

    def run() -> None:
        pressed = False
        print("[claude-talk] push-to-talk: press Enter to start talking, Enter again to send.", file=sys.stderr)
        for _line in sys.stdin:
            pressed = not pressed
            p = pressed
            def press(p: bool = p) -> None:
                session._handle(session.sm.on_ptt(p, session.clock()))

            loop.call_soon_threadsafe(press)
            print("[recording]" if p else "[sent]", file=sys.stderr)

    threading.Thread(target=run, daemon=True, name="ccva-ptt").start()


CONNECT_HINT = ("Hint: run 'claude' once and log in, or set CLAUDE_CODE_OAUTH_TOKEN from 'claude setup-token'. "
                "Check --cwd.")


def check_cwd(cfg: Config) -> str | None:
    """Resolve --cwd in place. Returns an error line if it is not an existing directory."""
    if cfg.cwd is None or cfg.fake:
        return None
    p = Path(cfg.cwd).expanduser()
    try:
        rp = p.resolve()
    except OSError:
        rp = p
    if not rp.is_dir():
        return f"claude-talk: --cwd folder not found: {cfg.cwd}"
    cfg.cwd = str(rp)
    return None


def _is_connect_error(e: BaseException) -> bool:
    from .session import BrainConnectError

    if isinstance(e, BrainConnectError):
        return True
    try:
        from claude_agent_sdk import CLIConnectionError, CLINotFoundError

        return isinstance(e, (CLIConnectionError, CLINotFoundError))
    except Exception:
        return False


def _connect_reason(e: BaseException) -> str:
    cause = getattr(e, "cause", e)
    msg = str(cause).strip().splitlines()[0] if str(cause).strip() else type(cause).__name__
    return msg[:200].rstrip(".")


_TEMP_DIRS: list[str] = []


def _cleanup_temp_dirs() -> None:
    while _TEMP_DIRS:
        shutil.rmtree(_TEMP_DIRS.pop(), ignore_errors=True)


def check_mode_safety(cfg: Config, env: dict[str, str] | None = None) -> str | None:
    """CT-11/CT-13/NF-06: refuse risky settings from voice. Inside Claude Code (CLAUDECODE set, the
    /talk path) every bypass is refused outright, with no override: the parent Claude can append
    flags through the pre-approved command prefix."""
    env = dict(os.environ if env is None else env)
    pm = cfg.permission_mode
    if env.get("CLAUDECODE"):
        banned = [name for name, on in (
            ("--project-settings", cfg.project_settings),
            ("--no-confirm-tools", cfg.confirm_tools is False),
            ("--allow-unsafe-mode-from-talk", cfg.allow_unsafe_mode_from_talk),
            ("--i-understand-voice-risk", cfg.i_understand_voice_risk),
            (f"--permission-mode {pm}", pm != "plan"),
            # R3-01: defense in depth for any path that reuses this check under CLAUDECODE
            (f"--brain {cfg.brain}", cfg.brain != "sdk"),
            ("--claude-cli", cfg.claude_cli != "claude"),
            ("--allowed-tools", bool(cfg.allowed_tools)),
            ("--disallowed-tools", list(cfg.disallowed_tools or []) not in ([], list(FROM_TALK_DISALLOWED_TOOLS))),
            ("--resume", bool(cfg.resume)),
            ("--allow-network-tools", bool(cfg.allow_network_tools)),
        ) if on]
        if banned:
            return (f"claude-talk: refusing {', '.join(banned)} when started from inside Claude Code (/talk); "
                    "run claude-talk in your own terminal for anything but plan mode with default safety.")
    if cfg.fake:
        return None
    if pm == "bypassPermissions" and not cfg.i_understand_voice_risk:
        return ("claude-talk: refusing bypassPermissions from voice: a misheard or echoed phrase could run any "
                "command. Pass --i-understand-voice-risk to allow it.")
    if cfg.brain == "cli" and pm != "plan" and cfg.confirm_tools:
        return ("claude-talk: --brain cli cannot ask for spoken tool confirmation; use the default sdk brain, "
                "plan mode, or --no-confirm-tools.")
    return None


def cmd_talk(cfg: Config) -> int:
    err = check_cwd(cfg) or check_mode_safety(cfg)
    if err:
        print(err, file=sys.stderr)
        return 2
    try:
        return _cmd_talk(cfg)
    finally:
        _cleanup_temp_dirs()


def _cmd_talk(cfg: Config) -> int:
    session, reader = build_session(cfg)

    async def runner():
        loop = asyncio.get_running_loop()
        installed = False
        if sys.platform != "win32":
            try:
                loop.add_signal_handler(signal.SIGINT, lambda: session.request_stop("ctrl_c"))
                installed = True
            except (NotImplementedError, RuntimeError):
                pass
        if cfg.push_to_talk and not cfg.text and not cfg.wav:
            _start_ptt_thread(session, loop)
        try:
            return await session.run(reader)
        finally:
            if installed:
                loop.remove_signal_handler(signal.SIGINT)

    try:
        result = asyncio.run(runner())
    except Exception as e:
        if not _is_connect_error(e):
            raise
        if cfg.continue_session and not cfg.fake:
            # /talk starts with --continue; a folder with no earlier Claude Code session starts fresh
            print("[claude-talk] no previous session to continue here; starting a new one", file=sys.stderr)
            cfg.continue_session = False
            return _cmd_talk(cfg)
        print(f"claude-talk: could not connect to Claude Code: {_connect_reason(e)}. {CONNECT_HINT}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        result = session.result
        result.session_id = result.session_id or session.brain.session_id
        result.reason = result.reason or "ctrl_c"
    print_end_summary(result, cfg)
    return 0


def print_end_summary(result: Any, cfg: Config) -> None:
    print(f"\n[claude-talk] session ended ({result.reason or 'done'}).")
    if result.latency:
        lt = result.latency
        print(f"[claude-talk] end-of-speech to first audio: median {lt['median_ms']:.0f} ms "
              f"(min {lt['min_ms']:.0f}, max {lt['max_ms']:.0f}, {int(lt['turns'])} turns)")
    sid = result.session_id
    if sid and not cfg.fake:
        print(f"Claude Code session id: {sid}")
        cd = f"cd {_shell_quote(cfg.cwd)} && " if cfg.cwd else ""
        print(f"Continue in the terminal:  {cd}claude --resume {sid}")
    elif sid:
        print(f"(fake session id: {sid})")


def _shell_quote(s: str) -> str:
    import shlex

    return shlex.quote(s) if os.name != "nt" else f'"{s}"'


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
