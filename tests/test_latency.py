from __future__ import annotations

import json

import pytest

from claude_code_voice_assistant.latency import MARKS, LatencyTracker


def test_breakdown_and_total(tmp_path):
    log = tmp_path / "lat.jsonl"
    tr = LatencyTracker(clock=lambda: 0.0, log_path=log)
    tr.new_turn()
    for i, m in enumerate(MARKS):
        tr.mark(m, 10.0 + i * 0.1)
    tr.mark("first_delta", 99.0)  # first occurrence wins
    tr.note("transcript", "hi")
    t = tr.finish_turn()
    exp = (len(MARKS) - 1) * 100.0
    assert t.breakdown_ms()["first_audio_out"] == pytest.approx(exp)
    assert t.total_ms() == pytest.approx(exp)
    assert f"first audio {exp:.0f} ms" in t.format()
    rec = json.loads(log.read_text().strip())
    assert rec["turn"] == 1 and rec["total_ms"] == pytest.approx(exp)
    assert "transcript" not in rec  # CT-10: timings only by default
    import os
    import stat

    if os.name != "nt":
        assert stat.S_IMODE(log.stat().st_mode) == 0o600
    tr2 = LatencyTracker(clock=lambda: 0.0, log_path=tmp_path / "c.jsonl", log_content=True)
    tr2.new_turn()
    tr2.mark("speech_end", 1.0)
    tr2.note("transcript", "hi")
    tr2.finish_turn()
    assert json.loads((tmp_path / "c.jsonl").read_text())["transcript"] == "hi"
    assert tr.summary()["median_ms"] == pytest.approx(exp)


def test_unknown_mark():
    with pytest.raises(ValueError):
        LatencyTracker().mark("bogus")


def test_clock_used_and_overwrite():
    t = [1.0]
    tr = LatencyTracker(clock=lambda: t[0])
    tr.mark("speech_end")
    t[0] = 2.0
    tr.mark("speech_end", overwrite=True)
    assert tr.current.marks["speech_end"] == 2.0


def test_summary_empty():
    assert LatencyTracker().summary() == {}
