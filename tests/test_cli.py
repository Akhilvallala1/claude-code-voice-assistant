from __future__ import annotations

import pytest

from claude_code_voice_assistant import cli

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_no_subcommand_defaults_to_talk():
    assert cli.normalize_argv([]) == ["talk"]
    assert cli.normalize_argv(["--text", "--fake"]) == ["talk", "--text", "--fake"]
    assert cli.normalize_argv(["doctor"]) == ["doctor"]


def test_talk_flags_map_to_config():
    ns = cli.parse(["--permission-mode", "acceptEdits", "--headphones", "--allowed-tools", "Read,Grep",
                    "--end-phrase", "bye", "--end-phrase", "see ya", "--continue", "--barge-in-ms", "250",
                    "--no-tool-status", "--speak-position", "start", "--no-config"])
    cfg = cli.config_from_args(ns, env={})
    assert cfg.permission_mode == "acceptEdits" and cfg.headphones is True
    assert cfg.allowed_tools == ["Read", "Grep"] and cfg.end_phrases == ["bye", "see ya"]
    assert cfg.continue_session and cfg.barge_in_ms == 250 and cfg.tool_status is False
    assert cfg.speak_position == "start"


def test_no_aec_alias_and_unset_flags_keep_defaults():
    cfg = cli.config_from_args(cli.parse(["talk", "--no-aec", "--no-config"]), env={})
    assert cfg.headphones is True and cfg.permission_mode == "plan" and cfg.tool_status is False


def test_bad_permission_mode_rejected():
    with pytest.raises(SystemExit):
        cli.parse(["--permission-mode", "yolo"])


def test_help_documents_everything(capsys):
    with pytest.raises(SystemExit):
        cli.parse(["--help"])
    out = capsys.readouterr().out
    for s in ("talk", "models", "devices", "doctor", "install-command", "--barge-in-ms", "--wav",
              "--resume", "bypassPermissions", "NOT Claude Code's built-in /voice"):
        assert s in out


def test_no_command_named_voice():
    _, subs = cli.build_parser()
    assert "voice" not in subs and all("voice" not in k for k in subs)


def test_install_command(tmp_path, capsys):
    assert cli.main(["install-command", "--dest", str(tmp_path)]) == 0
    dest = tmp_path / "talk.md"
    assert dest.read_text() == cli.command_source_text()
    dest.write_text("custom")
    assert cli.main(["install-command", "--dest", str(tmp_path)]) == 1
    assert cli.main(["install-command", "--dest", str(tmp_path), "--force"]) == 0
    assert "claude-talk talk" in dest.read_text()


def test_packaged_command_matches_integration_copy():
    integ = ROOT / "integrations" / "claude-code" / "commands" / "talk.md"
    assert integ.read_text() == cli.command_source_text()


def test_models_list(tmp_path, capsys):
    assert cli.main(["models", "list", "--model-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "moonshine-tiny-en" in out and "piper-lessac-medium" in out


def test_fake_text_session_end_to_end(monkeypatch, capsys, tmp_path):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("hello\ngoodbye\n"))
    rc = cli.main(["--text", "--fake", "--no-config", "--quiet", "--out-wav", str(tmp_path / "o.wav")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "session ended (end_phrase)" in out and "fake session id" in out
    assert (tmp_path / "o.wav").exists()


def test_end_summary_prints_resume_command(capsys):
    from claude_code_voice_assistant.config import Config
    from claude_code_voice_assistant.session import SessionResult

    cli.print_end_summary(SessionResult("abc-123", "end_phrase"), Config(cwd="my proj"))
    out = capsys.readouterr().out
    assert "claude --resume abc-123" in out and "Claude Code session id: abc-123" in out


def test_doctor_runs_without_secrets(monkeypatch, capsys):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-" + "ant-oat01-SHOULD-NOT-PRINT")
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    cli.main(["doctor"])
    out = capsys.readouterr().out
    assert "SHOULD-NOT-PRINT" not in out and "value not shown" in out


# ------------------------------------------------------------------ CT-11 / NF-06: /talk entry point
def _run_cli(args, env_extra):
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"), **env_extra)
    env.pop("ANTHROPIC_API_KEY", None)
    return subprocess.run([sys.executable, "-m", "claude_code_voice_assistant", *args], capture_output=True,
                          text=True, env=env, timeout=60)


def test_from_talk_parser_accepts_only_cwd():
    import pytest

    from claude_code_voice_assistant.cli import parse_from_talk

    assert parse_from_talk(["--cwd", "/x y"]) == "/x y"
    assert parse_from_talk(["--cwd=/p"]) == "/p"
    for bad in ([], ["--cwd"], ["--cwd", "/p", "--project-settings"], ["--project-settings", "--cwd", "/p"],
                ["--cwd", "/p", "--no-confirm-tools"], ["--cwd", "--headphones"], ["--cwd", "/p", "--continue"],
                ["--cwd", "/p", "--permission-mode", "acceptEdits"], ["--cwd=/p", "--fake"]):
        with pytest.raises(ValueError):
            parse_from_talk(bad)


def test_from_talk_config_is_hardcoded_safe(tmp_path):
    from claude_code_voice_assistant.cli import check_mode_safety, from_talk_config

    cfg = from_talk_config(str(tmp_path), env={})
    assert cfg.permission_mode == "plan" and not cfg.project_settings and cfg.confirm_tools
    assert cfg.continue_session and cfg.cwd == str(tmp_path)
    assert check_mode_safety(cfg, env={"CLAUDECODE": "1"}) is None


def test_cli_from_talk_rejects_extra_flags(tmp_path):
    for extra in (["--project-settings"], ["--no-confirm-tools"], ["--allow-unsafe-mode-from-talk"],
                  ["--i-understand-voice-risk"], ["--permission-mode", "bypassPermissions"], ["--fake"]):
        r = _run_cli(["from-talk", "--cwd", str(tmp_path), *extra], {"CLAUDECODE": "1"})
        assert r.returncode != 0, extra
        assert r.stderr.strip().count("\n") == 0 and "from-talk accepts exactly" in r.stderr


def test_cli_claudecode_refuses_bypass_flags(tmp_path):
    for flags in (["--project-settings"], ["--no-confirm-tools"], ["--allow-unsafe-mode-from-talk"],
                  ["--i-understand-voice-risk"], ["--permission-mode", "acceptEdits"],
                  ["--permission-mode", "acceptEdits", "--allow-unsafe-mode-from-talk"]):
        r = _run_cli(["talk", "--text", "--no-config", "--cwd", str(tmp_path), *flags], {"CLAUDECODE": "1"})
        assert r.returncode != 0, flags
        assert r.returncode == 2 and "from-talk --cwd" in r.stderr, (flags, r.stderr)
        assert r.stderr.strip().count("\n") == 0, (flags, r.stderr)
