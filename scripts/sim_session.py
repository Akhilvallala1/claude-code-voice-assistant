"""Headless multi-turn session on the REAL pipeline: real Silero VAD + real STT + real Claude Agent
SDK brain (your subscription) + real TTS, driven by a scripted 48 kHz stereo "microphone".

Mic audio is synthesized with a local TTS voice (not the assistant's), upsampled to 48 kHz stereo
with light room noise, and converted by the same MicConverter the live sounddevice path uses.
A timeline coroutine injects utterances depending on what the session is doing (tool running,
reply playing, listening), including fillers that must NOT become turns or barge-ins.

    python scripts/sim_session.py --out /tmp/ccva-sim

Writes <out>/sim_session_log.md, <out>/reply.wav and <out>/events.json (never into the repo).
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _simaudio as sa  # noqa: E402

from claude_code_voice_assistant.audio.aec import ReferenceBuffer  # noqa: E402
from claude_code_voice_assistant.audio.io import MicConverter, PlaybackBuffer, _PacedOutput  # noqa: E402
from claude_code_voice_assistant.audio.wavio import write_wav  # noqa: E402
from claude_code_voice_assistant.bench import wer  # noqa: E402
from claude_code_voice_assistant.brain import BrainOptions, make_brain  # noqa: E402
from claude_code_voice_assistant.config import Config, turn_timing  # noqa: E402
from claude_code_voice_assistant.models import ModelManager  # noqa: E402
from claude_code_voice_assistant.prompts import spoken_system_prompt  # noqa: E402
from claude_code_voice_assistant.session import SessionOptions, VoiceSession  # noqa: E402
from claude_code_voice_assistant.speech import build_engines  # noqa: E402
from claude_code_voice_assistant.turn import State, TurnConfig  # noqa: E402


class ScriptedMicIO:
    """AudioIO: plays into a recorded paced output; the mic is a queue of 48 kHz stereo segments
    on top of continuous room noise, converted to 16 kHz frames by MicConverter in real time."""

    def __init__(self, out_sr: int, reference: ReferenceBuffer, noise_rms: float = 0.002) -> None:
        self.playback = PlaybackBuffer(out_sr, reference)
        self._out = _PacedOutput(self.playback, realtime=True, record=True)
        self._lock = threading.Lock()
        self._pending = np.zeros((0, 2), np.float32)
        self._stop = threading.Event()
        self._noise = sa.to_stereo_mic(np.zeros(sa.MIC_SR * 20, np.float32), noise_rms, seed=7)
        self._npos = 0
        self.writes: list[tuple[float, int]] = []  # every block handed to the output device
        orig = self.playback.write

        def write(x, gen=None, _orig=orig):
            self.writes.append((time.monotonic(), len(x)))
            return _orig(x, gen=gen)
        self.playback.write = write

    def say(self, stereo48: np.ndarray) -> float:
        with self._lock:
            self._pending = np.concatenate([self._pending, stereo48])
            return len(self._pending) / sa.MIC_SR

    @property
    def talking(self) -> bool:
        with self._lock:
            return len(self._pending) > 0

    def start(self, cb) -> None:
        self._out.start()
        self._t = threading.Thread(target=self._run, args=(cb,), daemon=True, name="sim-mic")
        self._t.start()

    def _run(self, cb) -> None:
        conv = MicConverter(sa.MIC_SR)
        blk = sa.MIC_SR // 100
        nxt = time.monotonic()
        while not self._stop.is_set():
            n = self._noise[self._npos:self._npos + blk]
            self._npos = (self._npos + blk) % (len(self._noise) - blk)
            with self._lock:
                take = self._pending[:blk]
                self._pending = self._pending[blk:]
            x = n.copy()
            x[:len(take)] += take
            for f in conv.process(x):
                cb(f)
            nxt += 0.01
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.monotonic()

    def stop(self) -> None:
        self._stop.set()
        self._out.stop()

    def recorded(self) -> np.ndarray:
        r = self._out.recorded
        return np.concatenate(r) if r else np.zeros(0, np.float32)

    latency_ms = 0.0
    mic_finished = False


class LoggingTTS:
    """Wraps the real TTS: logs every synthesized string and whether any chunk was discarded."""

    def __init__(self, tts) -> None:
        self.tts = tts
        self.sample_rate = tts.sample_rate
        self.calls: list[dict] = []

    def synthesize(self, text, on_chunk):
        rec = {"t": time.monotonic(), "text": text, "chunks": 0, "dropped": 0, "written": 0, "drop_t": None}
        self.calls.append(rec)

        def cb(c):
            ok = on_chunk(c)
            rec["chunks"] += 1
            if ok:
                rec["written"] += len(c)
            else:
                rec["dropped"] += 1
                if rec["drop_t"] is None:
                    rec["drop_t"] = time.monotonic()  # when the chunk was discarded, not when synthesis began
            return ok
        self.tts.synthesize(text, cb)


def make_project(root: Path) -> Path:
    p = root / "demo-project"
    p.mkdir(parents=True, exist_ok=True)
    (p / "README.md").write_text("# Demo project\n\nA tiny calculator used to test a voice assistant.\n")
    (p / "calc.py").write_text("def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n\n\n"
                               "if __name__ == '__main__':\n    print(add(2, 3))\n")
    (p / "notes.txt").write_text("todo: add subtraction\n")
    return p


async def wait_for(cond, timeout: float, step: float = 0.02) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        await asyncio.sleep(step)
    return False


async def timeline(s: VoiceSession, mic: ScriptedMicIO, user, plan: list, log: list) -> None:
    def mark(msg):
        log.append((time.monotonic(), "SIM", msg))

    def ev_count(kind):
        return sum(1 for _, k, _ in s.result.events if k == kind)

    def listening():
        return s.sm.state is State.LISTENING and not s._reply_active and not mic.talking

    async def speak(key, wait_done=True):
        mark(f"user says: {key!r}")
        dur = mic.say(user[key])
        if wait_done:
            await asyncio.sleep(dur + 0.05)

    async def playing_for(sec, timeout=90):
        ok = await wait_for(lambda: mic.playback.is_playing and not mic.playback.paused
                            and s.sm.state is State.SPEAKING, timeout)
        if ok:
            await asyncio.sleep(sec)
        return ok

    await asyncio.sleep(2.5)  # background noise only: must not start a turn
    mark("2.5 s of room noise only")
    for step in plan:
        kind = step[0]
        if kind == "turn":
            _, key, extras = step
            await wait_for(listening, 120)
            await asyncio.sleep(0.8)
            n_tools = ev_count("tool")
            await speak(key)
            for ex in extras:
                if ex[0] == "filler_on_tool":
                    if await wait_for(lambda n_tools=n_tools: ev_count("tool") > n_tools or s.sm.state is State.SPEAKING, 60):
                        if ev_count("tool") > n_tools and s.sm.state is State.THINKING:
                            mark("tool running -> inject filler")
                            await speak(ex[1])
                        else:
                            mark("no tool before speech; filler-on-tool step skipped")
                elif ex[0] == "filler_on_tts":
                    if await playing_for(1.6):
                        mark("reply playing -> inject filler")
                        await speak(ex[1])
                    else:
                        mark("reply never played; filler-on-tts skipped")
                elif ex[0] == "barge":
                    if await playing_for(2.0):
                        mark("long reply playing -> real barge-in")
                        await speak(ex[1])
                    else:
                        mark("reply never played; barge skipped")
        elif kind == "idle_filler":
            await wait_for(listening, 120)
            await asyncio.sleep(1.0)
            await speak(step[1])
            await asyncio.sleep(1.5)
        elif kind == "end":
            await wait_for(listening, 180)
            await asyncio.sleep(1.0)
            await speak(step[1])
            await asyncio.sleep(4)
            if not s._done.is_set():
                s.request_stop("sim_end")


INTENDED = {
    "t1": "Is a project available, list the files.",
    "t2": "Which one is the biggest file?",
    "t3": "Tell me about each file in detail, one by one.",
    "barge": "Stop, just tell me how many files there are.",
    "bye": "Goodbye.",
}
FILLERS = {"f_and": "And?", "f_okay": "Okay.", "f_so": "So?", "f_okay2": "Okay."}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "ccva-sim"))
    ap.add_argument("--pause", type=float, default=0.5, help="mid-sentence pause in turn 1 (s)")
    ap.add_argument("--voice", default="kokoro-en")
    ap.add_argument("--sid", type=int, default=0)
    a = ap.parse_args()
    os.environ.pop("ANTHROPIC_API_KEY", None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proj = make_project(Path(tempfile.mkdtemp(prefix="ccva-sim-")))

    cfg = Config(headphones=True, permission_mode="plan", cwd=str(proj))
    mm = ModelManager()
    vad, stt, tts = build_engines(cfg, mm, log=lambda m: print(f"[sim] {m}", file=sys.stderr))
    ltts = LoggingTTS(tts)
    utts = sa.load_tts(mm, a.voice, a.sid)
    user = {}
    for k, txt in INTENDED.items():
        if k == "t1":
            x = sa.speech_with_pauses(utts, ["Is a project available,", "list the files."], a.pause)
        else:
            x = sa.synth48(utts, txt)
        user[k] = sa.to_stereo_mic(np.concatenate([sa.set_peak(x, 0.12), sa.silence48(0.05)]), 0.0)
    for k, txt in FILLERS.items():
        x = sa.synth48(utts, txt)
        # stretch slightly so the filler is long enough to open an utterance / barge-in check
        x = np.interp(np.arange(0, len(x), 0.7), np.arange(len(x)), x).astype(np.float32)
        user[k] = sa.to_stereo_mic(sa.set_peak(x, 0.15), 0.0)

    ms, bi = turn_timing(cfg)
    tc = TurnConfig(min_speech_ms=ms, barge_in_ms=bi, endpoint_ms=cfg.endpoint_ms,
                    barge_in_grace_ms=cfg.barge_in_grace_ms, end_phrases=tuple(cfg.end_phrases))
    bo = BrainOptions(cwd=cfg.cwd, permission_mode="plan", system_prompt_append=spoken_system_prompt("end"))
    brain = make_brain("sdk", bo)
    sent: list[str] = []
    orig_send = brain.send

    async def send(text):
        sent.append(text)
        async for ev in orig_send(text):
            yield ev
    brain.send = send

    ref = ReferenceBuffer()
    mic = ScriptedMicIO(tts.sample_rate, ref)
    console = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            console.write(s)
            sys.stdout.write(s)
            return len(s)

        def flush(self):
            sys.stdout.flush()

    so = SessionOptions(turn=tc, tool_status=cfg.tool_status, first_clause_chars=cfg.first_clause_chars)
    s = VoiceSession(brain, mic, vad, stt, ltts, so, reference=ref, out=Tee())
    plan = [
        ("turn", "t1", [("filler_on_tool", "f_and"), ("filler_on_tts", "f_okay")]),
        ("idle_filler", "f_so"),
        ("turn", "t2", [("filler_on_tts", "f_okay2")]),
        ("turn", "t3", [("barge", "barge")]),
        ("end", "bye"),
    ]
    simlog: list = []

    async def run():
        task = asyncio.ensure_future(s.run())
        await wait_for(lambda: s.sm.state is not State.IDLE, 120)
        tl = asyncio.ensure_future(timeline(s, mic, user, plan, simlog))
        try:
            res = await asyncio.wait_for(task, 600)
        finally:
            tl.cancel()
        return res

    t_start = time.monotonic()
    res = asyncio.run(run())
    write_wav(out / "reply.wav", mic.recorded(), tts.sample_rate)
    report(out, res, s, ltts, sent, simlog, console.getvalue(), t_start, a, proj)
    return 0


def report(out, res, s, ltts, sent, simlog, console, t0, a, proj) -> None:
    ev = sorted([(t, k, d) for t, k, d in res.events] + simlog, key=lambda e: e[0])
    (out / "events.json").write_text(json.dumps([(round(t - t0, 2), k, d) for t, k, d in ev], indent=1))
    lines = ["# claude-talk simulated session (real VAD + STT + Claude Agent SDK + TTS)", "",
             f"- mic: 48 kHz stereo, scripted, room noise; user voice `{a.voice}` sid {a.sid}; "
             f"turn-1 mid-sentence pause {a.pause:.2f} s",
             "- mode: --headphones (Null AEC), permission_mode=plan, temp project with README.md, calc.py, notes.txt",
             f"- STT `{type(s.stt).__name__}`, session result reason: `{res.reason}`", "",
             "## Timeline", "", "| t (s) | event | detail |", "|---:|---|---|"]
    for t, k, d in ev:
        if k == "claude":
            d = d.replace("\n", " ")[:300]
        lines.append(f"| {t - t0:7.2f} | {k} | {str(d).replace('|', '/')[:300]} |")
    lines += ["", "## TTS calls (every string sent to TTS)", ""]
    for c in ltts.calls:
        lines.append(f"- {c['t'] - t0:7.2f}s `{c['text']}` chunks={c['chunks']} dropped={c['dropped']}"
                     + (" (warmup: chunks discarded, never written to the device)" if c["text"] == "Ready." else ""))
    lines += ["", "## Console", "", "```", console.strip(), "```", ""]

    # ---------------- criteria
    crit = []
    sends = list(sent)
    exp_keys = ["t1", "t2", "t3", "barge"]
    # 1 accuracy
    accepted = [d for _, k, d in res.events if k == "you"]
    wers = {}
    for key in exp_keys + ["bye"]:
        ref = INTENDED[key]
        best = min((wer(ref, h) for h in accepted), default=1.0)
        wers[key] = best
    mean_wer = float(np.mean([wers[k] for k in exp_keys + ["bye"]]))
    acc_ok = all(w <= 0.2 for w in wers.values())
    crit.append(("Transcripts of real requests accurate (each WER <= 20%)", acc_ok,
                 ", ".join(f"{k}: {wers[k] * 100:.0f}%" for k in wers) + f"; mean {mean_wer * 100:.1f}%"))
    # 2 no false turns / barge-ins
    rejected = [d for _, k, d in res.events if k == "rejected"]
    bye_t = next((t for t, k, d in simlog if "'bye'" in str(d)), 1e18)
    n_int = sum(1 for t, k, _ in res.events if k == "interrupt" and t < bye_t)  # not the sim's own stop
    filler_sent = [x for x in sends if len(x.split()) < 2]
    false_ok = (len(sends) == 4 and n_int == 1 and not filler_sent)
    crit.append(("No false turns or barge-ins (4 sends: t1, t2, t3, barge; exactly 1 interrupt = the real barge-in)",
                 false_ok, f"sends={len(sends)} {sends!r}; interrupts={n_int}; rejected={rejected!r}"))
    # tool completion in turn 1
    t1_send = next((t for t, k, d in res.events if k == "send"), None)
    t2_send = [t for t, k, d in res.events if k == "send"][1:2]
    end_t = t2_send[0] if t2_send else 1e18
    tools_t1 = [d for t, k, d in res.events if k == "tool" and t1_send and t1_send <= t < end_t]
    intr_t1 = [t for t, k, d in res.events if k == "interrupted" and t1_send and t1_send <= t < end_t]
    tool_ok = bool(tools_t1) and not intr_t1
    crit.append(("Turn-1 tool calls ran to completion (not interrupted by fillers)", tool_ok,
                 f"tools={tools_t1}, interrupted={len(intr_t1)}"))
    # 3 spoken once
    turns = []
    cur = None
    for _t, k, d in res.events:
        if k == "send":
            cur = {"send": d, "spoken": [], "interrupted": False}
            turns.append(cur)
        elif k == "spoken" and cur is not None:
            cur["spoken"].append(d)
        elif k == "interrupted" and cur is not None:
            cur["interrupted"] = True
    dup = [tr["send"] for tr in turns if len(set(tr["spoken"])) != len(tr["spoken"])]
    done_turns = [tr for tr in turns if not tr["interrupted"]]
    once_ok = not dup and all(tr["spoken"] for tr in done_turns)
    crit.append(("Each answer spoken exactly once (no duplicate sentences; every completed turn spoke)", once_ok,
                 "; ".join(f"{tr['send'][:30]!r}: {len(tr['spoken'])} sentence(s)"
                           + (" [interrupted]" if tr["interrupted"] else "") for tr in turns)))
    # 4 no empty Claude lines / cut-offs
    empty = [ln for ln in console.splitlines() if ln.strip() == "Claude:"]
    barge_t = next((t for t, k, _ in res.events if k == "interrupt"), 1e18)
    # NF-15: a sentence whose chunks were discarded BEFORE the barge-in was accepted is a real
    # cut-off. A sentence that was still being synthesized when the user's barge-in was accepted
    # (its synthesis STARTED before the interrupt, its chunk was dropped AFTER it) belongs to the
    # interrupted turn and is correctly discarded, so the drop time is compared, not the start.
    cut = [c["text"] for c in ltts.calls if c["dropped"] and c["drop_t"] is not None
           and c["drop_t"] < barge_t - 0.05 and c["text"] != "Ready."]
    # ... and the paused reply must stay silent during the barge-in check (no new audio plays)
    checks = [t for t, k, _ in res.events if k == "barge_check"]
    ends = sorted(t for t, k, _ in res.events if k in ("resume", "interrupt"))
    bursts = list(getattr(s.audio.playback, "bursts", []))
    in_check = []
    for c0 in checks:
        c1 = next((t for t in ends if t >= c0), 1e18)
        in_check += [b for b in bursts if b[0] > c0 + 0.05 and b[0] < c1 - 0.05]
    first_send = next((t for t, k, _ in res.events if k == "send"), 1e18)
    warm_played = [w for w in s.audio.writes if w[0] < first_send]  # audio written before any reply
    cut_ok = not empty and not cut and not warm_played and not in_check
    crit.append(("No empty 'Claude:' lines, no cut-off speech in successful turns, warmup never played", cut_ok,
                 f"empty_lines={len(empty)}, cut_before_barge={cut}, warmup_played={len(warm_played)}, "
                 f"audio_started_in_barge_check={len(in_check)}"))
    overall = all(ok for _, ok, _ in crit)
    head = ["## Result: " + ("PASS" if overall else "FAIL"), "", "| criterion | result | evidence |", "|---|---|---|"]
    head += [f"| {n} | {'PASS' if ok else 'FAIL'} | {e.replace('|', '/')} |" for n, ok, e in crit]
    head += ["", f"- turns sent to Claude: {len(sends)}; accepted transcripts: {accepted!r}",
             f"- WER vs intended prompts: mean {mean_wer * 100:.1f}%", f"- reply audio: {out / 'reply.wav'}", ""]
    text = "\n".join(lines[:6] + head + lines[6:])
    (out / "sim_session_log.md").write_text(text)
    print("\n".join(head))
    print(f"log: {out / 'sim_session_log.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
