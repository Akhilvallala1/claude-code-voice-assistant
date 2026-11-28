from __future__ import annotations

import pytest

from claude_code_voice_assistant.text.splitter import SentenceSplitter


def split_all(text: str, **kw) -> list[str]:
    sp = SentenceSplitter(**kw)
    return sp.feed(text) + sp.flush()


def split_streamed(text: str, step: int, **kw) -> list[str]:
    sp = SentenceSplitter(**kw)
    out: list[str] = []
    for i in range(0, len(text), step):
        out += sp.feed(text[i : i + step])
    return out + sp.flush()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hello world. How are you?", ["Hello world.", "How are you?"]),
        ("Wow! Really?! Yes.", ["Wow!", "Really?!", "Yes."]),
        ("Pi is 3.14 roughly. Next.", ["Pi is 3.14 roughly.", "Next."]),
        ("Use version 2.0.1 now. Done.", ["Use version 2.0.1 now.", "Done."]),
        ("Dr. Smith arrived. He sat.", ["Dr. Smith arrived.", "He sat."]),
        ("Fruits, e.g. apples, are good. Yes.", ["Fruits, e.g. apples, are good.", "Yes."]),
        ("The U.S. economy grew. Okay.", ["The U.S. economy grew.", "Okay."]),
        ("Born in the U.S. and raised there.", ["Born in the U.S. and raised there."]),
        ("Wait... what happened? Nothing.", ["Wait... what happened?", "Nothing."]),
        ("I paused... Then I left.", ["I paused...", "Then I left."]),
        ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
        ("Open main.py and run it. Ok.", ["Open main.py and run it.", "Ok."]),
        ("Steps:\n1. Install it.\n2. Run it.", ["Steps:\n1. Install it.", "2. Run it."]),
        ("J. R. Tolkien wrote books. True.", ["J. R. Tolkien wrote books.", "True."]),
        ("First paragraph\n\nSecond paragraph", ["First paragraph", "Second paragraph"]),
        ("No terminator at all", ["No terminator at all"]),
        ("", []),
    ],
)
def test_split_cases(text, expected):
    assert split_all(text) == expected


@pytest.mark.parametrize("step", [1, 2, 3, 5, 7, 13])
def test_streamed_boundaries_match_whole(step):
    text = ("Dr. Who said 3.5 is fine. Really? Yes! Wait... what about e.g. this one. "
            "Then 1. one item.\n2. Another item. The end")
    assert split_streamed(text, step) == split_all(text)


def test_emits_early_before_stream_end():
    sp = SentenceSplitter()
    assert sp.feed("Hello there.") == []  # cannot decide without lookahead
    assert sp.feed(" Next") == ["Hello there."]
    assert sp.pending == " Next"


def test_decimal_split_across_deltas():
    sp = SentenceSplitter()
    out = sp.feed("It costs 3.")
    out += sp.feed("50 dollars. Ok")
    out += sp.flush()
    assert out == ["It costs 3.50 dollars.", "Ok"]


def test_long_clause_flushes_on_soft_boundary():
    clause = "this is a fairly long clause without any terminator, " * 6
    sp = SentenceSplitter(max_chars=120)
    out = sp.feed(clause)
    assert out, "long text must be flushed before the stream ends"
    assert all(len(s) <= 120 for s in out)
    assert out[0].endswith(",")


def test_long_run_without_spaces_is_cut():
    sp = SentenceSplitter(max_chars=50)
    out = sp.feed("x" * 130)
    assert [len(s) for s in out] == [50, 50]
    assert sp.flush() == ["x" * 30]


def test_reset():
    sp = SentenceSplitter()
    sp.feed("partial")
    sp.reset()
    assert sp.flush() == []
