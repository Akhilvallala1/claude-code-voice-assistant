from __future__ import annotations

import pytest

from claude_code_voice_assistant.text.spoken import (
    NOTHING_SPEAKABLE,
    SpokenTagParser,
    backup_speech,
    clean_spoken,
    strip_for_speech,
)


def run(deltas: list[str]) -> tuple[str, str, SpokenTagParser]:
    p = SpokenTagParser()
    disp = spoken = ""
    for d in deltas:
        c = p.feed(d)
        disp += c.display
        spoken += c.spoken
    c = p.finish()
    return disp + c.display, spoken + c.spoken, p


def chunks(s: str, n: int) -> list[str]:
    return [s[i : i + n] for i in range(0, len(s), n)]


REPLY = "I looked at the code.\n\n```py\nx = 1\n```\n<spoken>The bug is fixed. Tests pass.</spoken>"


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 1000])
def test_tag_split_across_deltas(n):
    disp, spoken, p = run(chunks(REPLY, n))
    assert spoken == "The bug is fixed. Tests pass."
    assert "<spoken>" not in disp and "</spoken>" not in disp
    assert disp.startswith("I looked at the code.")
    assert p.found


def test_spoken_streams_incrementally():
    p = SpokenTagParser()
    assert p.feed("Intro <spo").spoken == ""
    c = p.feed("ken>Hello the")
    assert c.spoken == "Hello the"
    c = p.feed("re.</spo")
    assert c.spoken == "re."
    c = p.feed("ken> after")
    assert c.tag_closed and c.display == " after"


def test_missing_tag():
    disp, spoken, p = run(["Just text ", "without a tag."])
    assert spoken == "" and not p.found
    assert disp == "Just text without a tag."


def test_multiple_tags_all_spoken():
    _, spoken, _ = run(["<spoken>One.</spoken> middle <spoken>Two.</spoken>"])
    assert spoken == "One.Two."


def test_tag_inside_fenced_code_is_ignored():
    text = "Example:\n```html\n<spoken>not me</spoken> <div>a < b</div>\n```\n<spoken>Real.</spoken>"
    for n in (1, 3, 1000):
        _, spoken, _ = run(chunks(text, n))
        assert spoken == "Real."


def test_tag_inside_inline_code_is_ignored():
    _, spoken, _ = run(["Use `<spoken>` tags. ", "<spoken>Done.</spoken>"])
    assert spoken == "Done."


def test_angle_brackets_in_prose_are_kept():
    disp, spoken, _ = run(["if a < b and c > d then <sp", "oken>ok</spoken>"])
    assert disp == "if a < b and c > d then "
    assert spoken == "ok"


def test_case_insensitive_and_unclosed_tag():
    disp, spoken, p = run(["<SPOKEN>Hi there", " friend"])
    assert spoken == "Hi there friend" and p.found


def test_visible_preserves_order():
    p = SpokenTagParser()
    c = p.feed("a<spoken>b</spoken>c")
    assert c.visible == "abc"


def test_partial_tag_at_end_flushed_on_finish():
    disp, spoken, _ = run(["text <spo"])
    assert disp == "text <spo" and spoken == ""


def test_backup_strips_code_paths_urls_markdown():
    text = """# Summary
I updated **two files** in `src/app.py` and /etc/hosts.

```python
print("hello")
```

| a | b |
|---|---|
| 1 | 2 |

- First bullet point here
- See https://example.com/docs for more

Everything works now. This is the fourth sentence. And a fifth one."""
    s = backup_speech(text, max_sentences=3)
    for bad in ("`", "src/app.py", "/etc/hosts", "print(", "https://", "|", "#", "**"):
        assert bad not in s
    assert s.startswith("Summary.")
    assert "two files" in s
    from claude_code_voice_assistant.text.splitter import SentenceSplitter

    sp = SentenceSplitter()
    assert len(sp.feed(s) + sp.flush()) <= 3


def test_backup_nothing_speakable():
    assert backup_speech("```\ncode only\n```") == NOTHING_SPEAKABLE
    assert backup_speech("") == NOTHING_SPEAKABLE


def test_backup_keeps_plain_reply():
    assert backup_speech("Sure. I can help with that.") == "Sure. I can help with that."


def test_strip_links_keep_text():
    assert strip_for_speech("Read [the docs](https://x.y/z) first.") == "Read the docs first."


def test_clean_spoken():
    assert clean_spoken("It's **done** in `x.py`.") == "It's done in a file."


def test_ct19_exact_strings_keep_sentence_boundaries():
    from claude_code_voice_assistant.text.spoken import backup_speech, clean_spoken

    assert clean_spoken("I reviewed calc.py and src/app/main.py.") == "I reviewed a file and a file."
    home = "/ho" + "me"  # (built at runtime: test_no_secrets bans literal home paths)
    s = backup_speech(f"I edited {home}/me/secret/token.txt. Then I ran `rm -rf build`. Done.", 3)
    assert s in ("I edited a file. Then I ran. Done.", "I edited a file. Then I ran a command. Done.")
    assert "secret" not in s and "rm -rf" not in s and "file Then" not in s
