"""CT-02: long utterances (12 s, 25 s) through the default offline STT (moonshine-base-en).

Needs real models (--run-models): speech is synthesized with piper-lessac-medium.
"""

from __future__ import annotations

import numpy as np
import pytest

from claude_code_voice_assistant.models import ModelManager, find_files

SENTENCES = [
    "open the session file and find the drain watchdog",
    "then explain why the interrupt takes so long to finish",
    "after that look at the playback buffer and tell me whether it is thread safe",
    "please also check the tests for the turn detector",
    "and suggest a simpler way to measure the latency of each reply",
    "finally write a short summary of what you changed",
]

def _wer(ref: str, hyp: str) -> float:
    def norm(s):
        return ["".join(c for c in w.lower() if c.isalnum()) for w in s.split() if any(c.isalnum() for c in w)]

    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))

def test_wer_helper():
    assert _wer("a b c", "a b c") == 0 and _wer("a b c d", "a x c") == 0.5

@pytest.fixture(scope="module")
def engines():
    from claude_code_voice_assistant.audio.wavio import resample
    from claude_code_voice_assistant.bench import make_tts
    from claude_code_voice_assistant.speech import make_stt

    mm = ModelManager()
    for mid in ("piper-lessac-medium", "moonshine-base-en"):
        if not mm.is_present(mid):
            pytest.skip(f"{mid} not downloaded")
    tts = make_tts(mm, "piper-lessac-medium", 2)
    spec = mm.spec("moonshine-base-en")
    stt = make_stt(spec.family, find_files(spec.family, mm.path("moonshine-base-en")))

    def synth(text: str) -> np.ndarray:
        from claude_code_voice_assistant.bench import synth as _s

        return resample(_s(tts, text), tts.sample_rate, 16000).astype(np.float32)

    return synth, stt

def _utterance(synth, seconds: float) -> tuple[str, np.ndarray]:
    """Concatenate sentences (with short natural pauses) until at least ``seconds`` long."""
    pause = np.zeros(int(0.25 * 16000), np.float32)
    words, parts, n, i = [], [np.zeros(4800, np.float32)], 0, 0
    while n < seconds * 16000:
        s = SENTENCES[i % len(SENTENCES)]
        a = synth(s)
        parts += [a, pause]
        words.append(s)
        n += len(a) + len(pause)
        i += 1
    return " ".join(words), np.concatenate(parts)

@pytest.mark.models
@pytest.mark.parametrize("seconds", [12, 25])
def test_long_utterance_wer(engines, seconds):
    synth, stt = engines
    ref, x = _utterance(synth, seconds)
    assert len(x) >= seconds * 16000
    hyp = stt.transcribe(x)
    assert hyp.strip(), "empty transcript for a long utterance (CT-02)"
    assert _wer(ref, hyp) <= 0.2, (ref, hyp)
