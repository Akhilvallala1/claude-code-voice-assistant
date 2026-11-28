import re
from pathlib import Path

from claude_code_voice_assistant.config import PYTHON_MAX, PYTHON_MIN, python_supported


def test_supported_versions():
    for minor in range(10, 15):
        assert python_supported((3, minor))
    assert not python_supported((3, 9))
    assert not python_supported((3, 15))


def test_pyproject_matches_bounds():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    m = re.search(r'^requires-python\s*=\s*"([^"]+)"', text, re.M)
    assert m
    spec = {p.strip() for p in m.group(1).split(",")}
    assert spec == {f">={PYTHON_MIN[0]}.{PYTHON_MIN[1]}", f"<{PYTHON_MAX[0]}.{PYTHON_MAX[1]}"}
