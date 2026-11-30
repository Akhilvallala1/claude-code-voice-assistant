"""The voice session runtime: wires audio, AEC, VAD, STT, brain and TTS to the turn state machine."""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .audio.aec import FRAME, SR, EchoCanceller, NullEchoCanceller, ReferenceBuffer
from .audio.gain import normalize_gain
from .brain.base import Brain, TextDelta, ToolUse, TurnDone
from .latency import LatencyTracker
from .speech.stt import STT
from .speech.tts import TTS
from .speech.vad import VAD
from .text.echo import SpokenEchoGuard
from .text.splitter import SentenceSplitter
from .text.spoken import SpokenTagParser, backup_speech, clean_spoken, speakable_tag
from .text.tool_status import ToolStatusAnnouncer
from .turn import (
    Action,
    EndSession,
    InterruptBrain,
    PausePlayback,
    ResumePlayback,
    SendToBrain,
    State,
    StopPlayback,
    TurnConfig,
    TurnStateMachine,
    UtteranceDiscarded,
    UtteranceEnded,
    UtteranceStarted,
    gate_transcript,
    is_end_phrase,
)


class BrainConnectError(RuntimeError):
    """Connecting to Claude Code failed (CLI missing, not logged in, bad cwd, ...)."""

    def __init__(self, cause: BaseException) -> None:
        self.cause = cause
        msg = str(cause).strip().splitlines()[0] if str(cause).strip() else type(cause).__name__
        super().__init__(f"{type(cause).__name__}: {msg}"[:300])


@dataclass
class SessionResult:
    session_id: str | None
    reason: str
    turns: int = 0
    latency: dict[str, float] = field(default_factory=dict)
    spoken: list[str] = field(default_factory=list)
    transcripts: list[str] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (transcript, reason)
    events: list[tuple[float, str, str]] = field(default_factory=list)  # (time, kind, detail) timeline


@dataclass
class SessionOptions:
    turn: TurnConfig = field(default_factory=TurnConfig)
    speak_position: str = "end"
    tool_status: bool = False  # speak "Running a command." etc. (opt-in: --tool-status)
    tool_status_interval_s: float = 4.0
    max_backup_sentences: int = 2
    max_spoken_sentences: int = 3  # hard cap on sentences spoken from one <spoken> tag
    echo_guard: bool = True  # reject transcripts that match Claude's own recent speech
    echo_window_s: float = 30.0
    echo_tail_s: float = 1.5
    echo_threshold: float = 0.65
    # barge-in candidate that stops being speech as soon as playback pauses is the speaker itself:
    # echo if it has less than this much speech after the pause (+ echo delay) and a weak text match
    echo_post_pause_s: float = 0.4
    echo_post_pause_min_speech_ms: float = 100.0
    echo_weak_threshold: float = 0.4
    max_sentence_chars: int = 220
    show_latency: bool = False
    latency_log: Path | None = None
    preroll_ms: float = 400.0  # audio kept from before VAD onset (word starts are quiet)
    normalize_gain: bool = True  # conservative level normalization before STT
    exit_after_reply: bool = False  # --wav: stop after the first full reply once the file is consumed
    warmup: bool = True
    drain_timeout_s: float = 8.0  # interrupted turn must reach its result within this time
    first_clause_chars: int = 0  # >0: speak the first clause of a reply as soon as it is complete
    quiet: bool = False


class VoiceSession:
    def __init__(self, brain: Brain, audio: Any, vad: VAD | None, stt: STT | None, tts: TTS | None,
                 opts: SessionOptions | None = None, aec: EchoCanceller | None = None,
                 reference: ReferenceBuffer | None = None, out: TextIO | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.brain = brain
        self.audio = audio
        self.vad = vad
        self.stt = stt
        self.tts = tts
        self.opts = opts or SessionOptions()
        self.aec = aec or NullEchoCanceller()
        self.reference = reference
        self.out = out or sys.stdout
        self.clock = clock
        self.sm = TurnStateMachine(self.opts.turn)
        self.latency = LatencyTracker(clock, self.opts.latency_log)
        self.announcer = ToolStatusAnnouncer(self.opts.tool_status_interval_s, clock, self.opts.tool_status)
        self.result = SessionResult(None, "")
        self._loop: asyncio.AbstractEventLoop | None = None
        self._frames: asyncio.Queue | None = None
        ring_ms = self.opts.preroll_ms + self.opts.turn.max_onset_lookback_s * 1000 + 200
        self._ring: deque[tuple[float, np.ndarray]] = deque(maxlen=int(ring_ms / 10) + 2)
        self._capture: list[np.ndarray] | None = None
        self._utt_id = 0
        self._gen = 0  # playback generation; bump to discard queued/in-flight speech
        self._tts_q: asyncio.Queue | None = None
        self._tts_busy = False
        self._reply_task: asyncio.Task | None = None
        self._reply_active = False
        self._brain_lock = asyncio.Lock()
        self._done = asyncio.Event()
        self._stt_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="ccva-stt")
        self._tts_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="ccva-tts")
        self._replies_finished = 0
        self._print_lock = threading.Lock()
        self._pending_interrupt = False
        self._streaming_stt = bool(getattr(stt, "streaming", False))
        self._stream_buf: list[np.ndarray] = []
        self._carry = ""  # words of a cut-off utterance to prepend to the next one
        self._last_sent = ""
        self._reply_audio = False
        self._barge_end_t: float | None = None  # speech end of an accepted tentative barge-in
        self._turn_spoken: list[str] = []  # normalized sentences enqueued in the current reply
        self._pause_t: float | None = None
        self._post_pause_speech_ms = 0.0
        self.echo = SpokenEchoGuard(self.opts.echo_window_s, self.opts.echo_tail_s, self.opts.echo_threshold, clock)

    def _event(self, kind: str, detail: str = "") -> None:
        self.result.events.append((self.clock(), kind, detail))

    # ------------------------------------------------------------------ output
    def _say(self, s: str, end: str = "\n") -> None:
        if self.opts.quiet:
            return
        with self._print_lock:
            self.out.write(s + end)
            self.out.flush()

    # ------------------------------------------------------------------ lifecycle
    async def run(self, text_input: Callable[[], str | None] | None = None) -> SessionResult:
        self._loop = asyncio.get_running_loop()
        self._frames = asyncio.Queue()
        self._tts_q = asyncio.Queue()
        if self.audio is not None:
            pb = self.audio.playback
            pb.on_start = lambda: self._loop.call_soon_threadsafe(self._on_playback_start)
        try:
            await self.brain.connect()
        except Exception as e:
            self._stt_pool.shutdown(wait=False, cancel_futures=True)
            self._tts_pool.shutdown(wait=False, cancel_futures=True)
            raise BrainConnectError(e) from e
        if self.opts.warmup:
            await self._warmup()
        tasks = [asyncio.ensure_future(self._tts_worker())]
        now = self.clock()
        self.sm.start(now)
        if self.audio is not None:
            self.audio.start(self._on_mic_frame_thread)
            lat = getattr(self.audio, "latency_ms", 0.0) or 0.0
            self.aec.set_delay_ms(int(lat))
        if text_input is None:
            tasks.append(asyncio.ensure_future(self._frame_loop()))
            hint = "Listening. Say 'goodbye' or 'end talk' to finish, or press Ctrl-C."
        else:
            tasks.append(asyncio.ensure_future(self._text_loop(text_input)))
            hint = "Text mode: type a message and press Enter (empty line or Ctrl-D ends)."
        self._say(f"[claude-talk] {hint}")
        try:
            await self._done.wait()
        except asyncio.CancelledError:
            self.result.reason = self.result.reason or "user"
        finally:
            await self._shutdown(tasks)
        return self.result

    async def _warmup(self) -> None:
        loop = asyncio.get_running_loop()
        if self.tts is not None:
            # synthesize and DISCARD: "Ready." must never reach the speakers or the AEC reference
            await loop.run_in_executor(self._tts_pool, lambda: self.tts.synthesize("Ready.", lambda c: True))
        if self.stt is not None:
            await loop.run_in_executor(self._stt_pool, lambda: self.stt.transcribe(np.zeros(SR // 2, np.float32)))

    def request_stop(self, reason: str = "user") -> None:
        if not self.result.reason:
            self.result.reason = reason
        self._handle(self.sm.stop(self.clock(), reason))
        self._done.set()

    async def _shutdown(self, tasks: list[asyncio.Future]) -> None:
        self._gen += 1
        if self.audio is not None:
            self.audio.playback.clear()
        if self._reply_task is not None and not self._reply_task.done():
            try:
                await self.brain.interrupt()
                await asyncio.wait_for(self._reply_task, 10.0)
            except Exception:
                self._reply_task.cancel()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.audio is not None:
            self.audio.stop()
        try:
            await self.brain.close()
        except Exception:
            pass
        self._stt_pool.shutdown(wait=False, cancel_futures=True)
        self._tts_pool.shutdown(wait=False, cancel_futures=True)
        self.result.session_id = self.brain.session_id
        self.result.turns = len(self.latency.turns)
        self.result.latency = self.latency.summary()

    # ------------------------------------------------------------------ input paths
    def _on_mic_frame_thread(self, frame: np.ndarray) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._frames.put_nowait, frame)
        except RuntimeError:
            pass  # loop shutting down

    async def _frame_loop(self) -> None:
        assert self._frames is not None
        while True:
            frame = await self._frames.get()
            self.process_frame(frame, self.clock())
            if self.opts.exit_after_reply and getattr(self.audio, "mic_finished", False):
                if self._replies_finished > 0 and self.sm.state is State.LISTENING:
                    self.request_stop("wav_done")
                    return
                if self._replies_finished == 0 and self.sm.state is State.LISTENING and not self._reply_active:
                    self.result.reason = "wav_done_no_speech"
                    self.request_stop("wav_done_no_speech")
                    return

    def process_frame(self, frame: np.ndarray, now: float) -> None:
        ref = self.reference.pop_frame() if self.reference is not None else np.zeros(FRAME, np.float32)
        clean = self.aec.process(frame, ref)
        speech = self.vad.is_speech(clean) if self.vad is not None else False
        self._ring.append((now, clean))
        if (speech and self._pause_t is not None and self.sm.state is State.BARGE_CHECK
                and now >= self._pause_t + self.opts.echo_post_pause_s):
            self._post_pause_speech_ms += self.opts.turn.frame_ms
        if self._capture is not None and self.sm.capturing:
            # (after the endpoint, while an interrupted reply drains, later audio is not this utterance)
            self._capture.append(clean)
            if self._streaming_stt:
                self._stream_buf.append(clean)
                if len(self._stream_buf) >= 4:  # hand 40 ms at a time to the decoder thread
                    self._stream_submit()
        self._handle(self.sm.on_frame(speech, now))

    async def _text_loop(self, read_line: Callable[[], str | None]) -> None:
        loop = asyncio.get_running_loop()
        while True:
            while self.sm.state is not State.LISTENING:
                if self.sm.state is State.IDLE:
                    return
                await asyncio.sleep(0.02)
            line = await loop.run_in_executor(None, read_line)
            if line is None or not line.strip():
                self.request_stop("eof")
                return
            self.latency.new_turn()
            now = self.clock()
            self.latency.mark("speech_end", now)
            self.latency.mark("stt_done", now)
            self.result.transcripts.append(line.strip())
            self._handle(self.sm.submit_text(line.strip(), now))

    # ------------------------------------------------------------------ actions
    def _handle(self, actions: list[Action]) -> None:
        for a in actions:
            if isinstance(a, UtteranceStarted):
                self._capture = [f for (t, f) in self._ring if t >= a.start_time - self.opts.preroll_ms / 1000.0 - 0.005]
                if self._streaming_stt:
                    self._stt_pool.submit(self.stt.begin)
                    self._stream_buf = list(self._capture)
                    self._stream_submit()
            elif isinstance(a, UtteranceEnded):
                audio = np.concatenate(self._capture) if self._capture else np.zeros(0, np.float32)
                self._capture = None
                if self._streaming_stt:
                    self._stream_submit()
                self._utt_id += 1
                if a.tentative:
                    self._barge_end_t = a.speech_end  # latency turn only if the barge-in is accepted
                else:
                    self.latency.new_turn()
                    self.latency.mark("speech_end", a.speech_end)
                    self.latency.mark("endpoint")
                asyncio.ensure_future(self._transcribe(self._utt_id, audio))
            elif isinstance(a, UtteranceDiscarded):
                if self._streaming_stt:
                    self._stream_buf = []
                    self._stt_pool.submit(self.stt.cancel)
                if a.tentative:
                    self._barge_end_t = None
                    if self.sm.state is State.THINKING and not self._reply_active and self._carry:
                        # safety net: a rejected barge-in from THINKING superseded a transcript
                        # that was never sent; send it now instead of hanging in THINKING
                        carry, self._carry = self._carry, ""
                        self._start_reply(carry)
                    continue
                self.latency.current = None
                if self.latency.turns:
                    self.latency.turns.pop()
            elif isinstance(a, SendToBrain):
                if self._barge_end_t is not None:
                    self.latency.new_turn()
                    self.latency.mark("speech_end", self._barge_end_t)
                    self.latency.mark("stt_done")
                    self._barge_end_t = None
                self._start_reply(a.text)
            elif isinstance(a, PausePlayback):
                self._event("barge_check")
                # acoustic echo check only makes sense if Claude was actually audible when we paused
                playing = self.audio is not None and self.audio.playback.is_playing
                self._pause_t = self.clock() if playing else None
                self._post_pause_speech_ms = 0.0
                if self.audio is not None:
                    self.audio.playback.pause()
            elif isinstance(a, ResumePlayback):
                self._event("resume")
                if self.audio is not None:
                    self.audio.playback.resume()
            elif isinstance(a, StopPlayback):
                self._stop_playback()
            elif isinstance(a, InterruptBrain):
                self._event("interrupt")
                self._interrupt_brain()
            elif isinstance(a, EndSession):
                if not self.result.reason:
                    self.result.reason = a.reason
                self._done.set()

    def _stream_submit(self) -> None:
        if not self._stream_buf:
            return
        chunk = np.concatenate(self._stream_buf)
        self._stream_buf = []
        try:
            self._stt_pool.submit(self.stt.feed, chunk, SR)
        except RuntimeError:
            pass  # pool shut down

    async def _transcribe(self, utt_id: int, audio: np.ndarray) -> None:
        loop = asyncio.get_running_loop()
        if self.stt is None or len(audio) < SR // 10:
            text = ""
            if self._streaming_stt:
                self._stt_pool.submit(self.stt.cancel)
        else:
            try:
                if self._streaming_stt:  # audio was decoded while the user spoke; flush the tail
                    text = await loop.run_in_executor(self._stt_pool, self.stt.end, SR)
                else:
                    if self.opts.normalize_gain:
                        audio = normalize_gain(audio)
                    text = await loop.run_in_executor(self._stt_pool, self.stt.transcribe, audio, SR)
            except Exception as e:
                self._say(f"[stt error] {type(e).__name__}: {e}")
                text = ""
        if utt_id != self._utt_id:
            # superseded by a newer utterance (barge-in while STT was running): the user kept
            # talking, so keep these words and send them together with the next utterance
            if text.strip():
                self._carry = (self._carry + " " + text.strip()).strip()
            return
        self.latency.mark("stt_done")
        now = self.clock()
        reject = None
        in_check = self.sm.state is State.BARGE_CHECK
        gate = gate_transcript(text, self.opts.turn.end_phrases, self.opts.turn.min_words, barge=in_check)
        # fillers/noise keep their gate reason; the echo guard decides only for would-be turns
        if (self.opts.echo_guard and gate is None and text.strip()
                and not is_end_phrase(text, self.opts.turn.end_phrases)):
            if self._pause_t is not None or self.sm.state is State.SPEAKING or (
                    self.audio is not None and self.audio.playback.is_playing):
                self.echo.note_playback(now)  # heard while Claude was (paused mid-)speaking
            m = self.echo.check(text, now)
            barge = self.sm.state is State.BARGE_CHECK and self._pause_t is not None
            # the "speaker went quiet with the pause" signal: own voice stops when playback pauses
            stopped = barge and self._post_pause_speech_ms < self.opts.echo_post_pause_min_speech_ms
            # AEC off: the speaker is heard raw and mid-playback STT fragments are too garbled for
            # text matching ("D. fire wolfer" for "privacy firewall"), so the acoustic signal alone decides
            weak = 0.0 if isinstance(self.aec, NullEchoCanceller) else self.opts.echo_weak_threshold
            if m.is_echo or (stopped and m.score >= weak):
                reject = "echo"
                self._event("echo", f"{text.strip()!r} score={m.score:.2f}"
                            + (f" post_pause_speech={self._post_pause_speech_ms:.0f}ms" if barge else ""))
        if self.sm.state is State.BARGE_CHECK:
            self._pause_t = None
        acts = self.sm.on_transcript(text, now, reject=reject)
        t = text.strip()
        rej = next((a for a in acts if isinstance(a, UtteranceDiscarded)), None)
        if rej is not None:
            if t:
                self._say(f"  [ignored: {t!r} ({rej.reason})]")
                self.result.rejected.append((t, rej.reason))
            self._event("rejected", f"{t!r} ({rej.reason})")
        elif t:
            self._say(f"\nYou: {t}")
            self.result.transcripts.append(t)
            self.latency.note("transcript", t)
            self._event("you", t)
        self._handle(acts)

    def _stop_playback(self) -> None:
        self._gen += 1
        if self._tts_q is not None:
            while not self._tts_q.empty():
                self._tts_q.get_nowait()
        if self.audio is not None:
            self.audio.playback.clear()

    def _interrupt_brain(self) -> None:
        if self._reply_active and not self._reply_audio and self._last_sent:
            # Barge-in before any reply audio: most likely the endpoint fired during a pause and
            # the user is still talking. Prefix the next utterance with what they already said.
            self._carry = (self._carry + " " + self._last_sent).strip()
        if self._reply_active:
            self._pending_interrupt = True
            asyncio.ensure_future(self.brain.interrupt())
            asyncio.ensure_future(self._drain_watchdog(self._reply_task))
        else:
            # Nothing streaming (e.g. barge-in while STT was running): drained already.
            self._utt_id += 1  # drop any in-flight transcript
            self._loop.call_soon(lambda: self._handle(self.sm.on_drain_complete(self.clock())))

    async def _drain_watchdog(self, task: asyncio.Task | None) -> None:
        """If an interrupted turn does not reach its result in time, abandon it and reconnect."""
        if task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), self.opts.drain_timeout_s)
            return
        except asyncio.TimeoutError:
            pass
        except Exception:
            return
        self._say("[claude-talk] interrupted turn did not finish; reconnecting to the session")
        task.cancel()
        try:
            await task
        except BaseException:
            pass
        self._reply_active = False
        self._pending_interrupt = False
        try:
            await self.brain.reset()
        except Exception as e:
            self._say(f"[brain reset failed] {type(e).__name__}: {e}")
        self.latency.finish_turn()
        self._handle(self.sm.on_drain_complete(self.clock()))

    def _on_playback_start(self) -> None:
        self._reply_audio = True
        if self.sm.state is State.THINKING:
            self.latency.mark("first_audio_out")
        self._handle(self.sm.on_playback_started(self.clock()))

    # ------------------------------------------------------------------ reply
    def _start_reply(self, text: str) -> None:
        if self._carry:
            text = f"{self._carry} {text}".strip()
            self._carry = ""
        self._last_sent = text
        self._reply_audio = False
        self._reply_active = True
        self._pending_interrupt = False
        self._reply_task = asyncio.ensure_future(self._run_reply(text))

    def _enqueue_speech(self, text: str, gen: int, status: bool = False) -> bool:
        t = clean_spoken(text)
        if not t or sum(c.isalnum() for c in t) < 2:
            return False  # empty or an obvious stub
        key = _norm_sentence(t)
        if not status:
            last = self._turn_spoken[-1] if self._turn_spoken else ""
            if key == last:
                return False  # same sentence twice in a row (e.g. a repeated paraphrase)
            self._turn_spoken.append(key)
            self.latency.mark("first_sentence_ready")
        self.result.spoken.append(t)
        self.echo.record(t, self.clock())
        self._event("spoken", t)
        if self.latency.current is not None:
            self.latency.current.info.setdefault("spoken", []).append(t)
        self._tts_q.put_nowait((gen, t))
        return True

    async def _run_reply(self, text: str) -> None:
        gen = self._gen
        turn = self.latency.current
        parser = SpokenTagParser()
        self.announcer.reset_turn()
        self._turn_spoken = []
        done: TurnDone | None = None
        started = [False]  # "Claude: " is printed lazily, at the first visible token

        def show(s: str) -> None:
            if not s:
                return
            if not started[0]:
                if not s.strip():
                    return
                started[0] = True
                s = "Claude: " + s.lstrip()
            self._say(s, end="")

        self._event("send", text)
        async with self._brain_lock:
            self.latency.mark("brain_send")
            try:
                async for ev in self.brain.send(text):
                    if isinstance(ev, TurnDone):
                        done = ev
                        break
                    if gen != self._gen or self._pending_interrupt:
                        continue  # draining after barge-in: discard
                    if isinstance(ev, TextDelta):
                        self.latency.mark("first_delta")
                        ch = parser.feed(ev.text)
                        show(ch.visible)
                    elif isinstance(ev, ToolUse):
                        busy = self._tts_busy or (self.audio is not None and self.audio.playback.is_playing)
                        line = self.announcer.on_tool_use(ev.name, busy)
                        self._say(f"\n  [tool: {ev.name}]" if started[0] else f"  [tool: {ev.name}]")
                        self._event("tool", ev.name)
                        if line:
                            self._enqueue_speech(line, gen, status=True)
            except Exception as e:
                done = TurnDone(self.brain.session_id, "error", self._pending_interrupt, True, f"{type(e).__name__}: {e}")
        self.latency.note("reply", parser.raw_text)
        interrupted = self._pending_interrupt or (done is not None and done.interrupted)
        if done is not None and done.session_id:
            self.result.session_id = done.session_id
        self._reply_active = False
        if interrupted:
            self._pending_interrupt = False
            if started[0]:
                self._say("")
                self._say("[interrupted]")
            self._event("interrupted", "")
            self.latency.finish_turn()
            self._handle(self.sm.on_drain_complete(self.clock()))
            return
        if gen == self._gen:
            tail = parser.finish()
            show(tail.visible)
            if started[0]:
                self._say("")
            self._event("claude", parser.raw_text)
            # Speak exactly once: only the LAST non-empty <spoken> tag of the turn; the backup
            # filter only when there was no tag at all and nothing was spoken yet.
            tags = [t for t in parser.tag_texts if clean_spoken(t)]
            spoken_any = False
            if tags:
                # defensive: never speak tables/code/markdown from the tag, never a monologue
                tag = speakable_tag(tags[-1])
                sp = SentenceSplitter(self.opts.max_sentence_chars, first_clause_chars=self.opts.first_clause_chars)
                sents = (sp.feed(tag) + sp.flush()) if tag else []
                for s in sents[: max(1, self.opts.max_spoken_sentences)]:
                    spoken_any |= self._enqueue_speech(s, gen)
            if not spoken_any and not parser.found and not self._turn_spoken:
                if done is not None and done.is_error:
                    self._say(f"[error] {done.error or done.subtype}")
                    self._enqueue_speech("Sorry, something went wrong. The details are on screen.", gen)
                else:
                    spoken = backup_speech(parser.raw_text, self.opts.max_backup_sentences)
                    sp = SentenceSplitter(self.opts.max_sentence_chars)
                    for s in sp.feed(spoken) + sp.flush():
                        self._enqueue_speech(s, gen)
        # wait for queued speech to be synthesized and played out
        while gen == self._gen and (not self._tts_q.empty() or self._tts_busy or
                                    (self.audio is not None and self.audio.playback.is_playing)):
            self.echo.note_playback(self.clock())  # echo tail counts from the end of playback
            await asyncio.sleep(0.01)
        if self._turn_spoken:
            self.echo.note_playback(self.clock())
        if gen != self._gen:
            # barge-in during playout (brain already finished): still log this turn's latency
            if turn is not None:
                turn.info["barged_in"] = True
                self.latency.finish_turn(turn)
            return
        lat = self.latency.finish_turn(turn)
        if lat is not None and self.opts.show_latency:
            self._say(lat.format())
        self._replies_finished += 1
        self._handle(self.sm.on_reply_finished(self.clock()))

    async def _tts_worker(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._tts_q is not None
        while True:
            gen, text = await self._tts_q.get()
            if gen != self._gen or self.tts is None or self.audio is None:
                continue
            self._tts_busy = True
            first = [True]

            def on_chunk(samples: np.ndarray, gen=gen, first=first) -> bool:
                if gen != self._gen:
                    return False
                if first[0]:
                    first[0] = False
                    loop.call_soon_threadsafe(self.latency.mark, "tts_first_chunk")
                self.audio.playback.write(samples)
                return True

            try:
                await loop.run_in_executor(self._tts_pool, self.tts.synthesize, text, on_chunk)
            except Exception as e:
                self._say(f"[tts error] {type(e).__name__}: {e}")
            finally:
                self._tts_busy = False


def _norm_sentence(s: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in s).split())
