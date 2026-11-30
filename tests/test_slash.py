import pytest

from claude_code_voice_assistant.text.slash import (
    SlashMatch,
    is_confirmation,
    is_denial,
    map_spoken_command,
)


@pytest.mark.parametrize("text", [
    "run code review", "code review", "Code review.", "one code review",
    "won code review", "ran code review", "run a code review", "do a code review",
    "run code reviews", "coat review", "run coat review", "please run code review",
    "can you run code review", "run code review now", "slash code review",
    "/code-review", "run the code review command", "Run code review!",
])
def test_code_review(text):
    m = map_spoken_command(text)
    assert m == SlashMatch("/code-review", False, "allowed", "/code-review")


@pytest.mark.parametrize("text", ["simplify", "run simplify", "Simplify.", "slash simplify"])
def test_simplify(text):
    assert map_spoken_command(text).prompt == "/simplify"
    assert not map_spoken_command(text).needs_confirm


@pytest.mark.parametrize("text", ["review", "run review", "slash review", "/review", "run a review"])
def test_review(text):
    m = map_spoken_command(text)
    assert m.command == "/review" and not m.needs_confirm


def test_generic_slash_args():
    m = map_spoken_command("slash review the session file")
    assert m.prompt == "/review the session file" and not m.needs_confirm
    assert map_spoken_command("run slash simplify").prompt == "/simplify"


@pytest.mark.parametrize("text", [
    "can you explain what code review means in this project and how it works",
    "I think you can run code review later",
    "what does simplify do",
    "hello there",
    "please review my changes to the parser",
    "",
    "   ",
    "tell me about slash commands",
    "the code is clear",
])
def test_not_commands(text):
    assert map_spoken_command(text) is None


@pytest.mark.parametrize("name", ["clear", "compact", "logout", "login", "init"])
def test_dangerous(name):
    for text in (f"run {name}", f"slash {name}", f"/{name}"):
        m = map_spoken_command(text)
        assert m.command == f"/{name}" and m.needs_confirm and m.reason == "dangerous"


def test_custom_available_needs_confirm():
    m = map_spoken_command("run danger", available={"danger", "review"})
    assert m == SlashMatch("/danger", True, "not-allowlisted", "/danger")
    assert map_spoken_command("run the danger command", {"danger"}).command == "/danger"
    assert map_spoken_command("slash danger", {"danger"}).needs_confirm


def test_unavailable():
    m = map_spoken_command("run code review", available={"review"})
    assert m == SlashMatch(None, False, "unavailable", "")
    # An unknown, undiscovered name is left as a normal request (not hijacked).
    assert map_spoken_command("run frobnicate", available={"review"}) is None


def test_unknown_without_available_is_normal_request():
    # "run tests" / "run frobnicate" must stay ordinary prompts for Claude.
    assert map_spoken_command("run frobnicate") is None
    assert map_spoken_command("run tests") is None


def test_fuzzy_needs_confirm():
    m = map_spoken_command("run simplifyy")
    assert m.command == "/simplify" and m.needs_confirm and m.reason == "fuzzy"
    m = map_spoken_command("run deploy-prd", available={"deploy-prod"})
    assert m.command == "/deploy-prod" and m.needs_confirm


def test_too_much_filler():
    assert map_spoken_command("hey claude can you please run code review") is None


def test_no_verbatim_flag():
    assert set(SlashMatch.__dataclass_fields__) == {"command", "needs_confirm", "reason", "prompt"}


@pytest.mark.parametrize("text", [
    "yes", "Yes, do it", "yes, run it", "do it", "confirm", "go ahead", "yeah sure",
    "okay go ahead",
])
def test_confirmation(text):
    assert is_confirmation(text)
    assert not is_denial(text)


@pytest.mark.parametrize("text", [
    "no", "cancel", "stop", "don't", "never mind", "No, don't do it", "nevermind",
])
def test_denial(text):
    assert is_denial(text)
    assert not is_confirmation(text)


@pytest.mark.parametrize("text", ["", "yes but first explain what it does", "maybe", "what is it"])
def test_neither(text):
    assert not is_confirmation(text)
    assert not is_denial(text)
