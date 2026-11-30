from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, ToolUseBlock
from claude_agent_sdk.types import StreamEvent

from claude_code_voice_assistant.brain import (
    BrainOptions,
    CliBrain,
    FakeBrain,
    FakeReply,
    SdkBrain,
    StreamJsonParser,
    TextDelta,
    ToolUse,
    TurnDone,
    make_brain,
)
from claude_code_voice_assistant.prompts import spoken_system_prompt

FIXTURE = Path(__file__).parent / "fixtures" / "cli_stream_sample.jsonl"
SID = "00000000-0000-4000-8000-000000000001"


def se(event: dict, parent=None) -> StreamEvent:
    return StreamEvent(uuid="u", session_id=SID, event=event, parent_tool_use_id=parent)


def text_delta(t: str, parent=None) -> StreamEvent:
    return se({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}}, parent)


def result(subtype="success", is_error=False) -> ResultMessage:
    return ResultMessage(subtype=subtype, duration_ms=1, duration_api_ms=1, is_error=is_error, num_turns=1,
                         session_id=SID)


class FakeSDKClient:
    """Mimics ClaudeSDKClient: query() then receive_response() until ResultMessage."""

    def __init__(self, script: list, after_interrupt: list | None = None):
        self.script = script
        self.after_interrupt = after_interrupt or [text_delta(" leftover"), result("error_during_execution", True)]
        self.queries: list[str] = []
        self.interrupted = False
        self.connected = False

    async def connect(self):
        self.connected = True

    async def query(self, prompt):
        self.queries.append(prompt)

    async def receive_response(self):
        for m in self.script:
            if self.interrupted:
                for x in self.after_interrupt:
                    yield x
                return
            await asyncio.sleep(0)
            yield m

    async def interrupt(self):
        self.interrupted = True

    async def disconnect(self):
        self.connected = False


async def collect(agen):
    return [e async for e in agen]


async def test_sdk_stream_dedups_full_message_and_maps_tools():
    script = [
        se({"type": "message_start"}),
        se({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t1", "name": "Read"}}),
        AssistantMessage(content=[ToolUseBlock(id="t1", name="Read", input={"file_path": "x"})], model="m"),
        text_delta("Hello "),
        text_delta("world."),
        text_delta("sub-agent text", parent="t9"),
        AssistantMessage(content=[TextBlock(text="Hello world.")], model="m"),
        AssistantMessage(content=[ToolUseBlock(id="t2", name="Bash", input={})], model="m"),
        result(),
    ]
    client = FakeSDKClient(script)
    b = SdkBrain(BrainOptions(), client_factory=lambda o: client)
    await b.connect()
    evs = await collect(b.send("hi"))
    assert evs == [ToolUse("Read", "t1"), TextDelta("Hello "), TextDelta("world."), ToolUse("Bash", "t2"),
                   TurnDone(SID, "success", False, False, None)]
    assert b.session_id == SID and client.queries == ["hi"]


async def test_sdk_text_block_used_when_no_deltas():
    client = FakeSDKClient([AssistantMessage(content=[TextBlock(text="Full.")], model="m"), result()])
    b = SdkBrain(BrainOptions(), client_factory=lambda o: client)
    evs = await collect(b.send("x"))
    assert evs[0] == TextDelta("Full.")


async def test_sdk_interrupt_then_drain():
    script = [text_delta(f"n{i} ") for i in range(50)] + [result()]
    client = FakeSDKClient(script)
    b = SdkBrain(BrainOptions(), client_factory=lambda o: client)
    await b.connect()
    seen = []
    async for ev in b.send("count"):
        seen.append(ev)
        if len(seen) == 3:
            await b.interrupt()
    assert isinstance(seen[-1], TurnDone)
    assert seen[-1].interrupted and seen[-1].subtype == "error_during_execution" and seen[-1].error is None
    # next turn works on the same session
    client.script, client.interrupted = [text_delta("ok"), result()], False
    evs = await collect(b.send("say ok"))
    assert evs == [TextDelta("ok"), TurnDone(SID, "success", False, False, None)]


async def test_sdk_error_during_execution_not_fatal_even_without_request():
    client = FakeSDKClient([result("error_during_execution", True)])
    b = SdkBrain(BrainOptions(), client_factory=lambda o: client)
    (done,) = await collect(b.send("x"))
    assert done.interrupted and done.error is None


async def test_sdk_real_error_and_exception():
    client = FakeSDKClient([result("error_max_turns", True)])
    b = SdkBrain(BrainOptions(), client_factory=lambda o: client)
    (done,) = await collect(b.send("x"))
    assert done.is_error and not done.interrupted and done.error

    class Boom(FakeSDKClient):
        async def query(self, prompt):
            raise RuntimeError("cli died")

    b2 = SdkBrain(BrainOptions(), client_factory=lambda o: Boom([]))
    (done,) = await collect(b2.send("x"))
    assert done.is_error and "cli died" in done.error


def test_sdk_build_options(monkeypatch):
    o = BrainOptions(cwd="proj", permission_mode="plan", model="sonnet", allowed_tools=["Read"],
                     disallowed_tools=["Bash"], resume="abc", system_prompt_append="RULES")
    opts = SdkBrain(o).build_options()
    assert opts.include_partial_messages is True
    assert opts.permission_mode == "plan" and opts.resume == "abc" and opts.model == "sonnet"
    assert opts.system_prompt == {"type": "preset", "preset": "claude_code", "append": "RULES"}
    assert opts.allowed_tools == ["Read"] and opts.disallowed_tools == ["Bash"]
    o2 = BrainOptions(continue_conversation=True)
    assert SdkBrain(o2).build_options().continue_conversation is True


async def test_sdk_connect_drops_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder-not-a-key")
    b = SdkBrain(BrainOptions(), client_factory=lambda o: FakeSDKClient([]))
    await b.connect()
    import os

    assert os.environ["ANTHROPIC_API_KEY"] == "placeholder-not-a-key"  # CT-23: process env untouched
    assert b.build_options().env["ANTHROPIC_API_KEY"] == ""


# ---------------------------------------------------------------- CLI brain
def test_stream_json_parser_on_recorded_sample():
    p = StreamJsonParser()
    evs = []
    for line in FIXTURE.read_text().splitlines():
        evs += p.feed_line(line)
    assert evs == [TextDelta("hi there"), TurnDone(SID, "success", False, False, None)]
    assert p.session_id == SID


def test_stream_json_parser_tools_subagents_garbage():
    p = StreamJsonParser()
    lines = [
        "not json",
        "[1,2]",
        json.dumps({"type": "stream_event", "event": {"type": "content_block_start",
                    "content_block": {"type": "tool_use", "id": "a", "name": "Grep"}}}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "a", "name": "Grep"}]}}),
        json.dumps({"type": "stream_event", "parent_tool_use_id": "a", "event": {"type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": "hidden"}}}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "no deltas came"}]}}),
        json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True, "session_id": "s2"}),
    ]
    evs = [e for line in lines for e in p.feed_line(line)]
    assert evs == [ToolUse("Grep", "a"), TextDelta("no deltas came"), TurnDone("s2", "error_during_execution", True, True, None)]


def test_cli_argv():
    o = BrainOptions(permission_mode="acceptEdits", model="opus", allowed_tools=["Read", "Grep"],
                     disallowed_tools=["Bash"], system_prompt_append="RULES", claude_cli="claude")
    b = CliBrain(o)
    argv = b.build_argv("hello")
    assert argv[:6] == ["claude", "-p", "--output-format", "stream-json", "--include-partial-messages", "--verbose"]
    assert argv[argv.index("--permission-mode") + 1] == "acceptEdits"
    assert argv[argv.index("--allowedTools") + 1] == "Read,Grep"
    assert argv[-2:] == ["--", "hello"] and "--resume" not in argv
    b.session_id = "abc"
    assert argv != b.build_argv("x") and b.build_argv("x")[b.build_argv("x").index("--resume") + 1] == "abc"
    c = CliBrain(BrainOptions(continue_conversation=True))
    assert "--continue" in c.build_argv("x")


def _fake_claude(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake_claude.py"
    script.write_text(body)
    if sys.platform == "win32":
        pytest.skip("shebang scripts not supported on Windows")
    exe = tmp_path / "claude"
    exe.write_text(f"#!{sys.executable}\nimport runpy; runpy.run_path({str(script)!r}, run_name='__main__')\n")
    exe.chmod(0o755)
    return str(exe)


async def test_cli_brain_with_fake_executable(tmp_path):
    body = f"""
import sys, json
lines = open({str(FIXTURE)!r}).read().splitlines()
assert "--resume" not in sys.argv or sys.argv[sys.argv.index("--resume")+1] == {SID!r}
for l in lines:
    print(l, flush=True)
"""
    b = CliBrain(BrainOptions(claude_cli=_fake_claude(tmp_path, body)))
    evs = await collect(b.send("hi"))
    assert evs == [TextDelta("hi there"), TurnDone(SID, "success", False, False, None)]
    assert b.session_id == SID
    evs = await collect(b.send("again"))  # resumes the same session
    assert evs[-1].session_id == SID


async def test_cli_brain_interrupt_drains(tmp_path):
    body = """
import json, time
for i in range(1000):
    print(json.dumps({"type": "stream_event", "session_id": "s", "event": {"type": "content_block_delta",
          "delta": {"type": "text_delta", "text": f"n{i} "}}}), flush=True)
    time.sleep(0.01)
"""
    b = CliBrain(BrainOptions(claude_cli=_fake_claude(tmp_path, body)))
    seen = []
    async for ev in b.send("count"):
        seen.append(ev)
        if len(seen) == 3:
            await b.interrupt()
    assert isinstance(seen[-1], TurnDone) and seen[-1].interrupted
    assert len(seen) == 4  # nothing after the interrupt besides the TurnDone


async def test_cli_brain_missing_executable():
    b = CliBrain(BrainOptions(claude_cli="definitely-not-a-real-claude-binary"))
    (done,) = await collect(b.send("x"))
    assert done.is_error and "not found" in done.error


async def test_cli_brain_nonzero_exit_reports_stderr(tmp_path):
    body = "import sys\nsys.stderr.write('auth failed')\nsys.exit(3)\n"
    b = CliBrain(BrainOptions(claude_cli=_fake_claude(tmp_path, body)))
    (done,) = await collect(b.send("x"))
    assert done.is_error and "auth failed" in done.error


# ---------------------------------------------------------------- fake brain + factory
async def test_fake_brain_scripted_and_interrupt():
    b = FakeBrain([FakeReply(["a", "b", "c"], tools=[(1, "Read")])])
    evs = await collect(b.send("x"))
    assert evs[:4] == [TextDelta("a"), ToolUse("Read", "tool-1"), TextDelta("b"), TextDelta("c")]
    assert evs[-1].subtype == "success"
    b2 = FakeBrain([FakeReply(["a"] * 100)], delay_s=0.01)
    seen = []
    async for ev in b2.send("y"):
        seen.append(ev)
        if len(seen) == 2:
            await b2.interrupt()
    assert seen[-1].interrupted and b2.log[-2:] == ["interrupt", "drained"]


def test_make_brain():
    assert isinstance(make_brain("sdk", BrainOptions()), SdkBrain)
    assert isinstance(make_brain("cli", BrainOptions()), CliBrain)
    assert isinstance(make_brain("fake", BrainOptions()), FakeBrain)
    with pytest.raises(ValueError):
        make_brain("other", BrainOptions())


def test_spoken_prompt_positions():
    end = spoken_system_prompt("end")
    start = spoken_system_prompt("start")
    assert "<spoken>" in end and "END" in end and "START" in start
    with pytest.raises(ValueError):
        spoken_system_prompt("middle")
