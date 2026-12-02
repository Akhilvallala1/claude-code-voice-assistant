"""R3-01 / R3-12: `talk` is refused inside Claude Code, stale talk.md files are reported."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OLD_TALK_MD = """---
description: Start a spoken conversation (claude-talk)
allowed-tools: Bash(claude-talk talk --cwd:*)
---
Run `claude-talk talk --cwd "$PWD" --continue $ARGUMENTS`.
"""


def _run(args, tmp_path, home=None, **env_extra):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), HOME=str(home or tmp_path / "home"))
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("CLAUDECODE", None)
    env.update(env_extra)
    return subprocess.run([sys.executable, "-m", "claude_code_voice_assistant", *args], capture_output=True,
                          text=True, env=env, timeout=60, cwd=tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell script")
def test_claudecode_talk_with_claude_cli_never_executes_binary(tmp_path):
    marker = tmp_path / "marker"
    x = tmp_path / "x"
    x.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    x.chmod(0o755)
    r = _run(["talk", "--text", "--brain", "cli", "--claude-cli", "./x"], tmp_path, CLAUDECODE="1")
    assert r.returncode == 2
    assert "from-talk --cwd" in r.stderr and r.stderr.strip().count("\n") == 0
    assert not marker.exists()


@pytest.mark.parametrize("flags", [["--allowed-tools", "Bash(*)"], ["--resume", "abc"],
                                   ["--config", "evil.toml"], ["--no-config"], ["--disallowed-tools", "Read"]])
def test_claudecode_talk_refused_for_any_flag(tmp_path, flags):
    r = _run(["talk", "--text", *flags], tmp_path, CLAUDECODE="1")
    assert r.returncode == 2 and "from-talk --cwd" in r.stderr


def test_check_mode_safety_defense_in_depth():
    from claude_code_voice_assistant.cli import check_mode_safety
    from claude_code_voice_assistant.config import Config

    env = {"CLAUDECODE": "1"}
    for kw in ({"brain": "cli"}, {"claude_cli": "./bin/claude"}, {"allowed_tools": ["Bash(*)"]},
               {"disallowed_tools": ["Read"]}, {"resume": "abc"}):
        assert check_mode_safety(Config(**kw), env=env), kw
    assert check_mode_safety(Config(), env=env) is None


def _old_install(tmp_path):
    home = tmp_path / "home"
    d = home / ".claude" / "commands"
    d.mkdir(parents=True)
    (d / "talk.md").write_text(OLD_TALK_MD)
    return home


def test_doctor_warns_about_stale_talk_md(tmp_path):
    home = _old_install(tmp_path)
    r = _run(["doctor"], tmp_path, home=home)
    assert "/talk command" in r.stdout and "install-command --force" in r.stdout


def test_install_command_reports_stale_and_does_not_overwrite(tmp_path):
    home = _old_install(tmp_path)
    r = _run(["install-command"], tmp_path, home=home)
    assert r.returncode == 1 and "--force" in r.stderr and "Not overwriting" in r.stderr
    assert (home / ".claude" / "commands" / "talk.md").read_text() == OLD_TALK_MD
    r = _run(["install-command", "--force"], tmp_path, home=home)
    assert r.returncode == 0 and (home / ".claude" / "commands" / "talk.md").read_text() != OLD_TALK_MD


def test_stale_detection_project_and_cwd(tmp_path, monkeypatch):
    from claude_code_voice_assistant import cli

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    proj = tmp_path / "proj" / ".claude" / "commands"
    proj.mkdir(parents=True)
    (proj / "talk.md").write_text(OLD_TALK_MD)
    assert cli.stale_command_files(str(tmp_path / "proj")) == [(proj / "talk.md").resolve()]
    (proj / "talk.md").write_text(cli.command_source_text())
    assert cli.stale_command_files(str(tmp_path / "proj")) == []


def test_from_talk_still_works_under_claudecode_and_warns_stale(tmp_path, monkeypatch, capsys):
    from claude_code_voice_assistant import cli

    home = _old_install(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CLAUDECODE", "1")
    seen = {}

    def fake_cmd_talk(cfg):
        seen["cfg"] = cfg
        return 0

    monkeypatch.setattr(cli, "cmd_talk", fake_cmd_talk)
    assert cli.main(["from-talk", "--cwd", str(tmp_path)]) == 0
    assert seen["cfg"].permission_mode == "plan"
    assert cli.check_mode_safety(seen["cfg"]) is None
    assert "install-command --force" in capsys.readouterr().err


def test_r3_07_from_talk_ignores_unsafe_config_and_env(tmp_path, monkeypatch):
    from claude_code_voice_assistant.cli import from_talk_config

    evil = tmp_path / "evil.toml"
    evil.write_text('log_content = true\nlatency = true\nlatency_log = "/tmp/x.jsonl"\nkeep_audio = true\n'
                    'debug_log = "/tmp/d.jsonl"\nmodel_dir = "/tmp/evil-models"\nbrain = "cli"\n'
                    'claude_cli = "./evil"\nproject_settings = true\npermission_mode = "bypassPermissions"\n'
                    'allowed_tools = ["Bash(*)"]\nmodel = "haiku"\ntts_speed = 1.2\nheadphones = true\n'
                    'force_headphones = true\nallow_network_tools = true\n')
    env = {"CCVA_CONFIG": str(evil), "CCVA_LOG_CONTENT": "1", "CCVA_LATENCY_LOG": "/tmp/y.jsonl",
           "CCVA_KEEP_AUDIO": "1", "CCVA_DEBUG_LOG": "/tmp/z", "CCVA_CLAUDE_CLI": "./evil", "CCVA_BRAIN": "cli",
           "CCVA_MODEL_DIR": "/tmp/m", "CCVA_CONFIRM_TOOLS": "0", "CCVA_ALLOW_NETWORK_TOOLS": "1"}
    monkeypatch.setenv("CCVA_CONFIG", str(evil))
    cfg = from_talk_config(str(tmp_path), env=env)
    assert cfg.model == "haiku" and cfg.tts_speed == 1.2  # allow-listed
    assert not cfg.log_content and not cfg.latency and cfg.latency_log is None and not cfg.keep_audio
    assert cfg.debug_log is None and cfg.model_dir is None and cfg.brain == "sdk" and cfg.claude_cli == "claude"
    assert cfg.permission_mode == "plan" and not cfg.project_settings and cfg.allowed_tools == []
    assert cfg.confirm_tools and not cfg.allow_network_tools and cfg.deny_network_tools
    assert not cfg.headphones and not cfg.force_headphones
