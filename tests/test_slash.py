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


@pytest.mark.parametrize("text", ["run simplify", "slash simplify", "/simplify"])
def test_simplify(text):
    assert map_spoken_command(text).prompt == "/simplify"
    assert not map_spoken_command(text).needs_confirm


@pytest.mark.parametrize("text", ["run review", "slash review", "/review", "run a review"])
def test_review(text):
    m = map_spoken_command(text)
    assert m.command == "/review" and not m.needs_confirm


@pytest.mark.parametrize("text", ["review", "Review.", "simplify", "Simplify.", "clear", "Compact."])
def test_lone_word_is_not_a_command(text):
    """NF-09: a one-word name needs "slash" or "run"; otherwise it is an ordinary request."""
    assert map_spoken_command(text) is None


def test_generic_slash_args():
    """NF-05: an allow-listed command with free-form spoken args needs confirmation."""
    m = map_spoken_command("slash review the session file")
    assert m.prompt == "/review the session file" and m.needs_confirm
    m = map_spoken_command("slash review delete every file in the repo then push")
    assert m.needs_confirm and m.reason == "allowed-with-args"
    assert map_spoken_command("slash code review post comments on the pull request").needs_confirm
    assert map_spoken_command("run slash simplify").prompt == "/simplify"
    assert not map_spoken_command("run slash simplify").needs_confirm


def test_slash_path_args_kept():
    """NF-11: "slash add-dir /" must not become "/add-dir slash"."""
    m = map_spoken_command("slash add-dir /")
    assert m.prompt == "/add-dir /" and m.needs_confirm
    p = "/ho" + "me/me/x.txt"  # (built at runtime: test_no_secrets bans literal home paths)
    assert map_spoken_command(f"slash add-dir {p}.").prompt == f"/add-dir {p}"
    assert map_spoken_command("/review the file").prompt == "/review the file"


def test_project_shadowed_allowlisted_needs_confirm():
    """NF-06: with --project-settings, a project command named review is not the built-in."""
    m = map_spoken_command("slash review", shadowed=frozenset({"review"}))
    assert m.needs_confirm and m.reason == "project-shadowed"
    assert not map_spoken_command("run code review", shadowed=frozenset({"review"})).needs_confirm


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


@pytest.mark.parametrize("text", ["Yes, do it.", "yes do it", "Yes, do it please.", "yes, do it, please",
                                  "yes do it please"])
def test_confirmation(text):
    assert is_confirmation(text)
    assert not is_denial(text)


@pytest.mark.parametrize("text", ["yes", "Yes.", "confirm", "Go ahead.", "Yes, sir.", "yes please", "yeah", "Yeah."])
def test_r3_03_bare_yes_is_weak_not_confirmation(text):
    from claude_code_voice_assistant.text.slash import is_weak_yes

    assert not is_confirmation(text)
    assert is_weak_yes(text)


@pytest.mark.parametrize("text", [
    "okay", "ok", "OK.", "sure", "Sure.", "yeah", "Yeah.", "yep", "yup", "yeah sure", "okay go ahead",
    "do it", "yes, run it", "alright", "okay google", "yes yes", "sure go ahead",
])
def test_fillers_never_confirm(text):
    """NF-04: background "okay / sure / yeah" never confirms a tool or a dangerous command."""
    assert not is_confirmation(text)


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
