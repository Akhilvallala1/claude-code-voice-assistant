"""R3-03: only "yes, do it" confirms; weak yeses deny; the prompt states a coarse risk class."""

from __future__ import annotations

import asyncio

import pytest

from claude_code_voice_assistant.text.slash import is_confirmation, is_weak_yes, risk_class
from test_r2_echo_confirm import bash_brain, run_with, speech, voice_session, wait_for, wait_quiet


@pytest.mark.parametrize("text", ["yes", "Yes.", "yes sir", "Yeah.", "go ahead", "confirm"])
def test_weak_yes_never_confirms(text):
    assert not is_confirmation(text) and is_weak_yes(text)


@pytest.mark.parametrize("text", ["Yes, do it.", "yes do it please", "Yes, do it, please."])
def test_yes_do_it_confirms(text):
    assert is_confirmation(text)


@pytest.mark.parametrize("tool,inp,want", [
    ("Bash", {"command": "rm -rf build"}, "delete files"),
    ("Bash", {"command": "cd x && rmdir y"}, "delete files"),
    ("Bash", {"command": "find . -name '*.pyc' -delete"}, "delete files"),
    ("Bash", {"command": "shred secret.txt"}, "delete files"),
    ("Bash", {"command": "curl https://example.com"}, "use the network"),
    ("Bash", {"command": "scp a host:b"}, "use the network"),
    ("Bash", {"command": "git push origin main"}, "git push"),
    ("Bash", {"command": "pip install requests"}, "install packages"),
    ("Bash", {"command": "npm install left-pad"}, "install packages"),
    ("Bash", {"command": "brew install jq"}, "install packages"),
    ("Bash", {"command": "pytest -q"}, "run a command"),
    ("Bash", {"command": "echo firm"}, "run a command"),
    ("Write", {"file_path": "/x"}, "change files"),
    ("Edit", {}, "change files"),
    ("MultiEdit", {}, "change files"),
    ("NotebookEdit", {}, "change files"),
    ("WebFetch", {"url": "https://x"}, "use the network"),
    ("WebSearch", {}, "use the network"),
    ("mcp__slack__send", {}, "use the network"),
    ("Task", {}, "run a command"),
])
def test_risk_class(tool, inp, want):
    assert risk_class(tool, inp) == want


async def _ask(s, tool, inp):
    s._loop = asyncio.get_running_loop()
    s._tts_q = asyncio.Queue()
    return await s.confirm_tool(tool, inp)


async def test_rm_prompt_says_delete_files_without_path():
    from claude_code_voice_assistant.brain import FakeBrain
    from test_qa_regressions import text_session

    s, _ = text_session(FakeBrain([]), confirm_tools=True, confirm_timeout_s=0.2)
    assert await _ask(s, "Bash", {"command": "rm -rf build"}) is False
    q = next(x for x in s.result.spoken if "wants to" in x)
    assert q == "Claude wants to delete files. Say yes, do it, or no."
    assert "build" not in q and "rm" not in q.split()


@pytest.mark.parametrize("answer,allowed", [("yes", False), ("yes sir", False), ("go ahead", False),
                                            ("confirm", False), ("yeah", False), ("yes, do it", True)])
async def test_text_mode_answers(answer, allowed):
    from claude_code_voice_assistant.brain import FakeBrain, FakeReply
    from test_qa_regressions import reader, text_session

    brain = FakeBrain([FakeReply(["<spoken>Done.</spoken>"], tools=[(0, "Bash")])])
    s, _ = text_session(brain, confirm_tools=True)
    await asyncio.wait_for(s.run(reader(["delete the build folder", answer, None])), 10)
    assert brain.log.count("tool:Bash:allow") == (1 if allowed else 0), brain.log
    if not allowed:
        assert "tool:Bash:deny" in brain.log


async def test_voice_yeah_transcribed_as_yes_denies():
    """Loopback voice path: the user says "Yeah." and STT returns "Yes" -> denied, with a hint."""
    brain = bash_brain()
    s, aio = voice_session(brain, ["delete the build folder", "Yes"], confirm_tools=True)

    async def driver():
        aio.inject(speech(0.6))
        await wait_for(lambda: s._slot is not None and s._slot.prompt_end is not None)
        await wait_quiet(aio, 0.8)
        aio.inject(speech(0.5))
        await wait_for(lambda: any(x.startswith("tool:") for x in brain.log))
        await asyncio.sleep(0.3)

    await run_with(s, driver)
    aio.stop()
    assert "tool:Bash:deny" in brain.log and "tool:Bash:allow" not in brain.log
    assert any("Say yes, do it to confirm" in x for x in s.result.spoken)
