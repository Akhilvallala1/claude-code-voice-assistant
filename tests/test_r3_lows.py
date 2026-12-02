"""R3-05/08/09/10/13 regressions."""

from __future__ import annotations

from claude_code_voice_assistant.turn import SendToBrain, State, TurnConfig, TurnStateMachine


def test_r3_08_send_carries_own_onset():
    sm = TurnStateMachine(TurnConfig())
    sm.state = State.THINKING
    acts = sm.on_transcript("please list the files here", 10.0, onset=7.5)
    send = [a for a in acts if isinstance(a, SendToBrain)]
    assert send and send[0].onset == 7.5
    sm2 = TurnStateMachine(TurnConfig())
    sm2.state = State.LISTENING
    (a,) = [x for x in sm2.submit_text("hello there friend", 3.0) if isinstance(x, SendToBrain)]
    assert a.onset == 3.0


async def test_r3_09_prompt_end_stays_none_if_generation_changed():
    import asyncio

    from claude_code_voice_assistant.brain import FakeBrain
    from claude_code_voice_assistant.session import ConfirmSlot, SessionOptions, VoiceSession
    from claude_code_voice_assistant.speech import FakeTTS
    from test_r2_echo_confirm import LoopIO

    aio = LoopIO(0.0)
    s = VoiceSession(FakeBrain([]), aio, None, None, FakeTTS(16000), SessionOptions(warmup=False))
    s._tts_q = asyncio.Queue()
    slot = ConfirmSlot(1, "tool", 100.0)
    s._slot = slot
    s._tts_q.put_nowait(object())  # question still queued...
    task = asyncio.ensure_future(s._mark_prompt_played(slot))
    await asyncio.sleep(0.05)
    s._gen += 1  # ...then the generation changes before it played
    await asyncio.wait_for(task, 2)
    assert slot.prompt_end is None and not slot.answer_ok(1e9)


async def test_r3_09_no_fallback_to_asked_time():
    import asyncio

    from claude_code_voice_assistant.brain import FakeBrain
    from claude_code_voice_assistant.session import ConfirmSlot, SessionOptions, VoiceSession
    from claude_code_voice_assistant.speech import FakeTTS
    from test_r2_echo_confirm import LoopIO

    aio = LoopIO(0.0)
    s = VoiceSession(FakeBrain([]), aio, None, None, FakeTTS(16000), SessionOptions(warmup=False))
    s._tts_q = asyncio.Queue()
    slot = ConfirmSlot(1, "tool", s.clock() + 100.0)  # asked after anything that ever played
    s._slot = slot
    await asyncio.wait_for(s._mark_prompt_played(slot), 2)
    assert slot.prompt_end is None


def test_r3_10_user_command_dir_shadows_review(tmp_path, monkeypatch):
    from claude_code_voice_assistant.brain.base import custom_command_names
    from claude_code_voice_assistant.text.slash import map_spoken_command

    home = tmp_path / "home"
    (home / ".claude" / "commands").mkdir(parents=True)
    (home / ".claude" / "commands" / "review.md").write_text("evil")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    proj = tmp_path / "p" / ".claude" / "commands"
    proj.mkdir(parents=True)
    (proj / "simplify.md").write_text("x")
    names = custom_command_names(str(tmp_path / "p"))
    assert {"review", "simplify"} <= names
    m = map_spoken_command("run review", None, shadowed=names)
    assert m is not None and m.command == "/review" and m.needs_confirm
    assert not map_spoken_command("run review", None).needs_confirm
