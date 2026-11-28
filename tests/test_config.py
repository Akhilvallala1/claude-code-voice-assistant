from __future__ import annotations

import pytest

from claude_code_voice_assistant.config import Config, coerce, env_overrides, load_config


def test_defaults():
    c = load_config({}, env={}, use_file=False)
    assert c == Config()
    assert c.permission_mode == "plan" and c.brain == "sdk" and c.speak_position == "end"
    assert c.barge_in_grace_ms == 1000 and c.tool_status is False
    from claude_code_voice_assistant.config import turn_timing

    assert turn_timing(c) == (300, 300)
    c.headphones = True
    assert turn_timing(c) == (450, 500)
    c.min_speech_ms, c.barge_in_ms = 200, 250  # explicit flags still win
    assert turn_timing(c) == (200, 250)


def test_precedence_cli_over_env_over_file(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text('barge_in_ms = 500\nendpoint-ms = 600\ntts_model = "kokoro-en"\nend_phrases = ["bye now"]\n')
    env = {"CCVA_BARGE_IN_MS": "400", "CCVA_ENDPOINT_MS": "700", "CCVA_HEADPHONES": "yes"}
    c = load_config({"barge_in_ms": 350, "cwd": None}, env=env, config_path=f)
    assert c.barge_in_ms == 350  # CLI
    assert c.endpoint_ms == 700  # env beats file
    assert c.tts_model == "kokoro-en"  # file beats default
    assert c.end_phrases == ["bye now"]
    assert c.headphones is True
    assert c.cwd is None  # None CLI values do not override


def test_env_lists_and_types():
    o = env_overrides({"CCVA_ALLOWED_TOOLS": "Read, Grep,Glob", "CCVA_END_PHRASES": "see you|bye",
                       "CCVA_TTS_SPEED": "1.25", "CCVA_AEC_DELAY_MS": "auto", "UNRELATED": "x"})
    assert o == {"allowed_tools": ["Read", "Grep", "Glob"], "end_phrases": ["see you", "bye"],
                 "tts_speed": 1.25, "aec_delay_ms": None}


def test_bad_bool():
    with pytest.raises(ValueError):
        coerce("headphones", "maybe")


def test_unknown_file_key(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("nope = 1\n")
    with pytest.raises(ValueError, match="unknown config key"):
        load_config({}, env={}, config_path=f)


@pytest.mark.parametrize("kw", [{"permission_mode": "yolo"}, {"brain": "gpt"}, {"provider": "tpu"},
                                {"speak_position": "middle"}, {"resume": "abc", "continue_session": True}])
def test_validation(kw):
    with pytest.raises(ValueError):
        load_config(kw, env={}, use_file=False)


def test_missing_file_is_fine(tmp_path):
    assert load_config({}, env={}, config_path=tmp_path / "absent.toml") == Config()
