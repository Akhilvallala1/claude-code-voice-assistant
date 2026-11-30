"""The voice session runtime: wires audio, AEC, VAD, STT, brain and TTS to the turn state machine."""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO, cast

import numpy as np

from .audio.aec import FRAME, SR, EchoCanceller, NullEchoCanceller, ReferenceBuffer
from .audio.gain import normalize_gain
from .brain.base import Brain, TextDelta, ToolUse, TurnDone
from .latency import DebugLog, LatencyTracker
from .speech.stt import STT, StreamingSTT
from .speech.tts import TTS
from .speech.vad import VAD
from .text.echo import SpokenEchoGuard
from .text.slash import SlashMatch, is_confirmation, is_denial, map_spoken_command
from .text.splitter import SentenceSplitter
from .text.spoken import SpokenTagParser, backup_speech, clean_spoken, speakable_tag
from .text.tool_status import ToolStatusAnnouncer
from .turn import (
    Action,
    Cancelled,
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
    starts_with_interrupt_word,
)

# tools that change files or run commands: spoken confirmation outside plan mode (CT-13)
CONFIRM_TOOLS = frozenset({"Bash", "Write", "Edit", "MultiEdit", "NotebookEdit"})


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
    # AEC off (NullEchoCanceller): hands-free barge-in must start with an interrupt word and
    # needs this much sustained speech (the mic hears Claude raw)
    no_aec_interrupt_word: bool = True
    no_aec_barge_in_ms: float = 500.0
    post_playout_extra_ms: float = 300.0  # LISTENING hold after playout: device latency + this
    stt_no_text_min_speech_ms: float = 1000.0  # empty STT for this much speech: say so
    thinking_notice_s: float = 90.0  # no brain event for this long: "Still working..."
    turn_timeout_s: float = 600.0  # no brain event for this long: abandon the turn and reconnect
    tool_cue: bool = True  # say "On it." at the first tool use of a turn when nothing was spoken
    confirm_tools: bool = False  # outside plan mode: spoken "yes, do it" before Bash/Write/Edit
    confirm_timeout_s: float = 30.0
    spoken_commands: bool = True  # "run code review" -> /code-review (fixed allow-list)
    debug_log: Path | None = None
    log_content: bool = False  # --log-content: transcripts/replies in the latency log
    max_frame_queue: int = 1000  # 10 s of mic frames; older frames are dropped (counted)
    playout_stall_s: float = 1.0  # is_playing but no output callback for this long: give up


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
        self._no_aec = False
        self._adc_times: deque[float | None] = deque()
        self.dbg = DebugLog(self.opts.debug_log, clock)
        if self.dbg:
            self.sm.on_transition = lambda a, b, t: self.dbg("state", frm=a.name, to=b.name)
        if isinstance(self.aec, NullEchoCanceller) and self.opts.no_aec_interrupt_word and audio is not None:
            # no AEC: Claude's voice reaches the mic raw. Only "stop, ..." style barge-ins interrupt.
            # (enforced in _transcribe only when Claude was audible: a barge-in during silent
            # THINKING cannot be echo, so "...in the source folder" continuations still work)
            self._no_aec = True
            self.sm.cfg.barge_in_ms = max(self.sm.cfg.barge_in_ms, self.opts.no_aec_barge_in_ms)
        self.latency = LatencyTracker(clock, self.opts.latency_log, self.opts.log_content)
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
        self.frames_dropped = 0
        self._capture_speech_ms = 0.0
        self._last_brain_event_t: float | None = None
        self._turn_notice_given = False
        self._confirm: asyncio.Future | None = None
        self._pending_slash: SlashMatch | None = None
        self._tool_cue_given = False
        self._bg_tasks: set[asyncio.Future] = set()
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
        self._frames = asyncio.Queue(self.opts.max_frame_queue)
        self._tts_q = asyncio.Queue()
        if self.audio is not None:
            pb = self.audio.playback
            pb.on_start = lambda: self._loop.call_soon_threadsafe(self._on_playback_start)
        if self.opts.confirm_tools:
            bo = getattr(self.brain, "opts", None)
            if bo is not None and hasattr(bo, "pre_tool_confirm"):
                bo.pre_tool_confirm = self.confirm_tool
            elif hasattr(self.brain, "pre_tool_confirm"):
                self.brain.pre_tool_confirm = self.confirm_tool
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
            self.sm.cfg.post_playout_holdoff_ms = float(lat) + self.opts.post_playout_extra_ms
        tasks.append(asyncio.ensure_future(self._monitor()))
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
        tts = self.tts
        if tts is not None:
            # synthesize and DISCARD: "Ready." must never reach the speakers or the AEC reference
            await loop.run_in_executor(self._tts_pool, lambda: tts.synthesize("Ready.", lambda c: True))
        stt = self.stt
        if stt is not None:
            await loop.run_in_executor(self._stt_pool, lambda: stt.transcribe(np.zeros(SR // 2, np.float32)))

    def request_stop(self, reason: str = "user") -> None:
        if not self.result.reason:
            self.result.reason = reason
        self._handle(self.sm.stop(self.clock(), reason))
        self._done.set()

    async def _shutdown(self, tasks: Sequence[asyncio.Future[Any]]) -> None:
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
            # CT-09: capture time of this frame (PortAudio ADC clock) when the backend provides it
            loop.call_soon_threadsafe(self._put_frame, frame, getattr(self.audio, "mic_frame_adc_time", None))
        except RuntimeError:
            pass  # loop shutting down

    def _put_frame(self, frame: np.ndarray, t_adc: float | None = None) -> None:
        assert self._frames is not None
        try:
            self._frames.put_nowait(frame)
            self._adc_times.append(t_adc)
        except asyncio.QueueFull:
            self.frames_dropped += 1  # event loop stalled: drop rather than grow without bound

    async def _frame_loop(self) -> None:
        assert self._frames is not None
        while True:
            frame = await self._frames.get()
            t_adc = self._adc_times.popleft() if self._adc_times else None
            self.process_frame(frame, self.clock(), t_adc)
            if self.opts.exit_after_reply and getattr(self.audio, "mic_finished", False):
                if self._replies_finished > 0 and self.sm.state is State.LISTENING:
                    self.request_stop("wav_done")
                    return
                if self._replies_finished == 0 and self.sm.state is State.LISTENING and not self._reply_active:
                    self.result.reason = "wav_done_no_speech"
                    self.request_stop("wav_done_no_speech")
                    return

    def process_frame(self, frame: np.ndarray, now: float, t_adc: float | None = None) -> None:
        ref = self.reference.pop_frame(t_adc) if self.reference is not None else np.zeros(FRAME, np.float32)
        clean = self.aec.process(frame, ref)
        speech = self.vad.is_speech(clean) if self.vad is not None else False
        self._ring.append((now, clean))
        if (speech and self._pause_t is not None and self.sm.state is State.BARGE_CHECK
                and now >= self._pause_t + self.opts.echo_post_pause_s):
            self._post_pause_speech_ms += self.opts.turn.frame_ms
        if self._capture is not None and self.sm.capturing:
            if speech:
                self._capture_speech_ms += self.opts.turn.frame_ms
            # (after the endpoint, while an interrupted reply drains, later audio is not this utterance)
            self._capture.append(clean)
            if self._streaming_stt:
                self._stream_buf.append(clean)
                if len(self._stream_buf) >= 4:  # hand 40 ms at a time to the decoder thread
                    self._stream_submit()
        self._handle(self.sm.on_frame(speech, now))

    async def _read_line(self, read_line: Callable[[], str | None]) -> str | None:
        """Read stdin on a DAEMON thread: a blocked read must never keep the process alive
        after Ctrl-C (the default executor is joined at interpreter exit)."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()

        def run() -> None:
            try:
                r: Any = read_line()
            except BaseException as e:  # noqa: BLE001
                r = e
            if not loop.is_closed():
                try:
                    def _set(r: Any = r) -> None:
                        if not fut.done():
                            fut.set_result(r)

                    loop.call_soon_threadsafe(_set)
                except RuntimeError:
                    pass

        threading.Thread(target=run, name="ccva-stdin", daemon=True).start()
        r = await fut
        if isinstance(r, BaseException):
            return None
        return r

    async def _text_loop(self, read_line: Callable[[], str | None]) -> None:
        while True:
            while self.sm.state is not State.LISTENING:
                if self.sm.state is State.IDLE:
                    return
                if self._confirm is not None and not self._confirm.done():
                    ans = await self._read_line(read_line)
                    if self._confirm is not None and not self._confirm.done():
                        self._confirm.set_result(bool(ans) and is_confirmation(ans or ""))
                    continue
                await asyncio.sleep(0.02)
            line = await self._read_line(read_line)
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
                self._capture_speech_ms = 0.0
                self._capture = [f for (t, f) in self._ring if t >= a.start_time - self.opts.preroll_ms / 1000.0 - 0.005]
                se = self._stream_engine()
                if se is not None:
                    self._stt_pool.submit(se.begin)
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
                se = self._stream_engine()
                if se is not None:
                    self._stream_buf = []
                    self._stt_pool.submit(se.cancel)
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
                self._send_or_command(a.text)
            elif isinstance(a, Cancelled):
                self._event("cancelled")
                self.dbg("cancelled")
                self._carry = ""
                self._say("  [stopped]")
                self._enqueue_speech("Okay, stopped.", self._gen, status=True)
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
                self.dbg("interrupt_sent", carry_ok=a.carry_ok, reply_active=self._reply_active)
                self._interrupt_brain(a.carry_ok)
            elif isinstance(a, EndSession):
                if not self.result.reason:
                    self.result.reason = a.reason
                self._done.set()

    def _stream_engine(self) -> StreamingSTT | None:
        """The STT as a streaming engine, or None when streaming STT is not in use."""
        if not self._streaming_stt or self.stt is None:
            return None
        return cast(StreamingSTT, self.stt)

    def _stream_submit(self) -> None:
        if not self._stream_buf:
            return
        chunk = np.concatenate(self._stream_buf)
        self._stream_buf = []
        se = self._stream_engine()
        if se is None:
            return
        try:
            self._stt_pool.submit(se.feed, chunk, SR)
        except RuntimeError:
            pass  # pool shut down

    async def _transcribe(self, utt_id: int, audio: np.ndarray) -> None:
        loop = asyncio.get_running_loop()
        if self.stt is None or len(audio) < SR // 10:
            text = ""
            se = self._stream_engine()
            if se is not None:
                self._stt_pool.submit(se.cancel)
        else:
            try:
                se = self._stream_engine()
                if se is not None:  # audio was decoded while the user spoke; flush the tail
                    text = await loop.run_in_executor(self._stt_pool, se.end, SR)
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
            # ("Stop, ..." is the user even if it was short: Claude never says that to itself)
            stopped = (barge and self._post_pause_speech_ms < self.opts.echo_post_pause_min_speech_ms
                       and not starts_with_interrupt_word(text))
            # AEC off: the speaker is heard raw and mid-playback STT fragments are too garbled for
            # text matching ("D. fire wolfer" for "privacy firewall"), so the acoustic signal alone decides
            weak = 0.0 if isinstance(self.aec, NullEchoCanceller) else self.opts.echo_weak_threshold
            if m.is_echo or (stopped and m.score >= weak):
                reject = "echo"
                self._event("echo", f"{text.strip()!r} score={m.score:.2f}"
                            + (f" post_pause_speech={self._post_pause_speech_ms:.0f}ms" if barge else ""))
        audible = self._pause_t is not None or self.echo.in_tail(now)
        if self.sm.state is State.BARGE_CHECK:
            self._pause_t = None
        if (reject is None and in_check and gate is None and self._no_aec and audible and text.strip()
                and not starts_with_interrupt_word(text) and not is_end_phrase(text, self.opts.turn.end_phrases)
                and (self._confirm is None or self._confirm.done()) and self._pending_slash is None):
            # CT-01: no AEC and Claude was audible: only "stop, ..." style barge-ins interrupt
            reject = "no_interrupt_word"
        if reject is None and self._confirm is not None and not self._confirm.done() and text.strip():
            # a pending "yes, do it" question takes the answer; nothing reaches Claude as a turn
            yes, no = is_confirmation(text), is_denial(text)
            if yes or no:
                self._confirm.set_result(yes)
                self._say(f"  [{'confirmed' if yes else 'denied'}: {text.strip()!r}]")
                reject = "confirmation"
        if (not text.strip() and self.sm.state is State.THINKING
                and self._capture_speech_ms >= self.opts.stt_no_text_min_speech_ms):
            # CT-02: never drop a real utterance silently
            self._say("  [stt: no text]")
            self._event("stt_no_text", f"{self._capture_speech_ms:.0f}ms")
            self._enqueue_speech("Sorry, I didn't catch that.", self._gen, status=True)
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

    def _interrupt_brain(self, carry_ok: bool = True) -> None:
        if not carry_ok:
            self._carry = ""
        if carry_ok and self._reply_active and not self._reply_audio and self._last_sent:
            # Barge-in before any reply audio: most likely the endpoint fired during a pause and
            # the user is still talking. Prefix the next utterance with what they already said.
            self._carry = (self._carry + " " + self._last_sent).strip()
        if self._reply_active:
            self._pending_interrupt = True
            self._spawn(self._interrupt_and_log())
            self._spawn(self._drain_watchdog(self._reply_task))
        else:
            # Nothing streaming (e.g. barge-in while STT was running): drained already.
            self._utt_id += 1  # drop any in-flight transcript
            ev_loop = self._loop
            if ev_loop is not None:
                ev_loop.call_soon(lambda: self._handle(self.sm.on_drain_complete(self.clock())))

    async def _drain_watchdog(self, task: asyncio.Task | None) -> None:
        """If an interrupted turn does not reach its result in time, abandon it and reconnect."""
        if task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), self.opts.drain_timeout_s)
            return
        except asyncio.TimeoutError:
            pass
        except BaseException:
            # the reply task died: it may not have released the state machine
            if self.sm.state is State.INTERRUPTING:
                self._reply_active = False
                self._pending_interrupt = False
                self._handle(self.sm.on_drain_complete(self.clock()))
            return
        self.dbg("drain_watchdog_fired", **self._debug_state())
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
        finally:
            self.latency.finish_turn()
            self._handle(self.sm.on_drain_complete(self.clock()))

    def _on_playback_start(self) -> None:
        self._reply_audio = True
        if self.sm.state is State.THINKING:
            self.latency.mark("first_audio_out")
        self._handle(self.sm.on_playback_started(self.clock()))

    # ------------------------------------------------------------------ background helpers
    def _spawn(self, coro: Any) -> asyncio.Future:
        """ensure_future whose exception is always reported (never "Task exception was never retrieved")."""
        t = asyncio.ensure_future(coro)
        self._bg_tasks.add(t)
        t.add_done_callback(self._task_done)
        return t

    def _task_done(self, t: asyncio.Future) -> None:
        self._bg_tasks.discard(t)
        if t.cancelled():
            return
        e = t.exception()
        if e is not None:
            self._say(f"[error] background task failed: {type(e).__name__}: {e}")
            self.dbg("task_error", error=type(e).__name__)

    async def _interrupt_and_log(self) -> None:
        t0 = self.clock()
        try:
            await self.brain.interrupt()
        finally:
            self.dbg("interrupt_returned", ms=round((self.clock() - t0) * 1000, 1))

    def _debug_state(self) -> dict[str, Any]:
        pb = self.audio.playback if self.audio is not None else None
        last = getattr(pb, "last_read_t", None) if pb is not None else None
        return {
            "state": self.sm.state.name,
            "reply_active": self._reply_active,
            "pending_interrupt": self._pending_interrupt,
            "tts_busy": self._tts_busy,
            "tts_q": self._tts_q.qsize() if self._tts_q is not None else 0,
            "playback_queued": pb.queued_samples if pb is not None else 0,
            "playback_paused": pb.paused if pb is not None else False,
            "playback_playing": pb.is_playing if pb is not None else False,
            "last_output_callback_age_s": round(time.monotonic() - last, 3) if last else None,
            "last_brain_event_age_s": (round(self.clock() - self._last_brain_event_t, 3)
                                       if self._last_brain_event_t is not None else None),
            "frames_dropped": self.frames_dropped,
        }

    async def _monitor(self) -> None:
        """Turn watchdog (CT-07) and debug heartbeat (CT-08), once per 0.25 s."""
        hb = 0.0
        while True:
            await asyncio.sleep(0.25)
            now = self.clock()
            if self.dbg and now - hb >= 1.0:
                hb = now
                self.dbg("heartbeat", **self._debug_state())
            if not self._reply_active or self._pending_interrupt or self._last_brain_event_t is None:
                continue
            if self._confirm is not None and not self._confirm.done():
                self._last_brain_event_t = now  # waiting for the user, not for Claude
                continue
            idle = now - self._last_brain_event_t
            if idle >= self.opts.turn_timeout_s:
                self.dbg("turn_timeout", **self._debug_state())
                self._say(f"\n[error] Claude did not respond for {idle:.0f} s; abandoning the turn and reconnecting")
                await self._abandon_turn()
            elif idle >= self.opts.thinking_notice_s and not self._turn_notice_given:
                self._turn_notice_given = True
                self.dbg("thinking_notice", **self._debug_state())
                self._say("  [still working; say 'stop' to cancel]")
                self._enqueue_speech("Still working. Say stop to cancel.", self._gen, status=True)

    async def _abandon_turn(self) -> None:
        task = self._reply_task
        self._pending_interrupt = True
        try:
            await asyncio.wait_for(self.brain.interrupt(), 3.0)
        except BaseException:  # noqa: BLE001
            pass
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001
                pass
        self._reply_active = False
        self._pending_interrupt = False
        try:
            await self.brain.reset()
        except Exception as e:
            self._say(f"[brain reset failed] {type(e).__name__}: {e}")
        self.latency.finish_turn()
        self._recover_state()
        self._enqueue_speech("Sorry, that took too long. The details are on screen.", self._gen, status=True)

    def _recover_state(self) -> None:
        """Release the state machine after a turn ended abnormally."""
        now = self.clock()
        st = self.sm.state
        if st is State.INTERRUPTING:
            self._handle(self.sm.on_drain_complete(now))
        elif st in (State.THINKING, State.SPEAKING, State.BARGE_CHECK):
            self._handle(self.sm.on_reply_finished(now))

    # ------------------------------------------------------------------ tool confirmation (CT-13)
    async def confirm_tool(self, tool_name: str, tool_input: dict[str, Any] | None = None) -> bool:
        """Ask out loud before a tool changes files or runs a command. True = allow."""
        if tool_name not in CONFIRM_TOOLS:
            return True
        summary = _tool_summary(tool_name, tool_input or {})
        loop = asyncio.get_running_loop()
        self._confirm = loop.create_future()
        self._say(f"\n  [confirm] Claude wants to {summary}. Say 'yes, do it' or 'no'.")
        self.dbg("confirm_asked", tool=tool_name)
        # wait until earlier speech has played so the question is heard in order
        self._enqueue_speech(f"Claude wants to {summary}. Say yes, do it, or no.", self._gen, status=True)
        try:
            ok = bool(await asyncio.wait_for(asyncio.shield(self._confirm), self.opts.confirm_timeout_s))
        except asyncio.TimeoutError:
            ok = False
            self._say("  [confirm] no answer; denied")
        finally:
            self._confirm = None
        self._event("confirm", f"{tool_name}={'allow' if ok else 'deny'}")
        self.dbg("confirm_answer", tool=tool_name, allow=ok)
        return ok

    # ------------------------------------------------------------------ reply
    def _send_or_command(self, text: str) -> None:
        """Spoken slash commands: a fixed read-only allow-list runs directly, anything else needs a
        spoken confirmation (CT/section D). Plain requests go to Claude unchanged."""
        if self._pending_slash is not None:
            pend, self._pending_slash = self._pending_slash, None
            if is_confirmation(text):
                self._run_command(pend.prompt)
                return
            if is_denial(text):
                self._say("  [command cancelled]")
                self._enqueue_speech("Okay, not running it.", self._gen, status=True)
                self._handle(self.sm.on_reply_finished(self.clock()))
                return
        m = None
        if self.opts.spoken_commands:
            avail = set(getattr(self.brain, "slash_commands", None) or []) or None
            m = map_spoken_command(text, avail)
        if m is None:
            self._start_reply(text)
            return
        if m.command is None:
            self._say(f"  [command unavailable: {m.reason}]")
            self._enqueue_speech("That command isn't available here.", self._gen, status=True)
            self._handle(self.sm.on_reply_finished(self.clock()))
            return
        if m.needs_confirm:
            self._pending_slash = m
            name = m.command.lstrip("/")
            self._say(f"  [confirm command: {m.command}] say 'yes' to run it")
            self._enqueue_speech(f"Do you want to run the {name} command? Say yes to run it.", self._gen, status=True)
            self._handle(self.sm.on_reply_finished(self.clock()))
            return
        self._run_command(m.prompt)

    def _run_command(self, prompt: str) -> None:
        name = prompt.split()[0]
        self._say(f"  [command: {name}]")
        self._event("command", name)
        self.latency.note("command", name)
        self.dbg("command", name=name)
        self._start_reply(prompt)

    def _start_reply(self, text: str) -> None:
        if self._carry:
            text = f"{self._carry} {text}".strip()
            self._carry = ""
            self._say("  [merged with previous request]")
            self._event("merged", text)
        self._last_sent = text
        self._reply_audio = False
        self._reply_active = True
        self._pending_interrupt = False
        self._turn_notice_given = False
        self._tool_cue_given = False
        self._last_brain_event_t = self.clock()
        self._reply_task = asyncio.ensure_future(self._run_reply(text))
        self._reply_task.add_done_callback(self._reply_done)

    def _reply_done(self, t: asyncio.Future) -> None:
        if t.cancelled():
            return
        e = t.exception()
        if e is not None:  # _run_reply already recovers; this is a last-resort report
            self._say(f"[error] reply task failed: {type(e).__name__}: {e}")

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
        if self._tts_q is not None:
            self._tts_q.put_nowait((gen, t))
        return True

    async def _run_reply(self, text: str) -> None:
        """CT-07: whatever fails after the stream, the state machine is always released."""
        try:
            await self._run_reply_inner(text)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._reply_active = False
            self._pending_interrupt = False
            self._say(f"\n[error] {type(e).__name__}: {e}")
            self._event("error", f"{type(e).__name__}: {e}")
            self.dbg("reply_error", error=type(e).__name__)
            try:
                self.latency.finish_turn()
            except Exception:
                pass
            self._recover_state()

    async def _run_reply_inner(self, text: str) -> None:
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
            self.dbg("brain_send")
            try:
                async for ev in self.brain.send(text):
                    self._last_brain_event_t = self.clock()
                    if self.dbg:
                        self.dbg("brain_event", type=type(ev).__name__)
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
                        elif (self.opts.tool_cue and not self._tool_cue_given and not busy
                              and not self._turn_spoken):
                            # CT-12: a short audible cue instead of 7-9 s of dead air on tool turns
                            self._tool_cue_given = True
                            self._enqueue_speech("On it.", gen, status=True)
            except Exception as e:
                done = TurnDone(self.brain.session_id, "error", self._pending_interrupt, True, f"{type(e).__name__}: {e}")
        if self.dbg:
            self.dbg("turn_done", subtype=done.subtype if done else None,
                     interrupted=bool(done and done.interrupted))
        if self.opts.log_content:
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
        await self._wait_playout(gen)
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

    async def _wait_playout(self, gen: int) -> None:
        """Wait for queued speech to be synthesized and played out. CT-08 playout watchdog: if the
        output callback stops (device switch, CoreAudio stall) while audio is queued, give up."""
        assert self._tts_q is not None
        pb = self.audio.playback if self.audio is not None else None
        while gen == self._gen and (not self._tts_q.empty() or self._tts_busy or (pb is not None and pb.is_playing)):
            now = self.clock()
            self.echo.note_playback(now)  # echo tail counts from the end of playback
            last = getattr(pb, "last_read_t", None) if pb is not None else None
            if (pb is not None and pb.is_playing and not pb.paused and not self._tts_busy and last is not None
                    and time.monotonic() - last >= self.opts.playout_stall_s):
                self.dbg("playout_stalled", **self._debug_state())
                self._say("  [audio output stalled; skipping the rest of the reply audio]")
                pb.clear()
                break
            await asyncio.sleep(0.01)
        if self._turn_spoken:
            self.echo.note_playback(self.clock())

    async def _tts_worker(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._tts_q is not None
        while True:
            gen, text = await self._tts_q.get()
            if gen != self._gen or self.tts is None or self.audio is None:
                continue
            self._tts_busy = True
            first = [True]
            pbgen = getattr(self.audio.playback, "generation", None)

            def on_chunk(samples: np.ndarray, gen: int = gen, first: list[bool] = first,
                         pbgen: int | None = pbgen) -> bool:
                if gen != self._gen:
                    return False
                if first[0]:
                    first[0] = False
                    loop.call_soon_threadsafe(self.latency.mark, "tts_first_chunk")
                # CT-20: the buffer re-checks the generation under its lock (a clear() between
                # the check above and this write must drop the chunk)
                self._pb_write(samples, pbgen)
                return True

            try:
                await loop.run_in_executor(self._tts_pool, self.tts.synthesize, text, on_chunk)
            except Exception as e:
                self._say(f"[tts error] {type(e).__name__}: {e}")
            finally:
                self._tts_busy = False

    def _pb_write(self, samples: np.ndarray, pbgen: int | None) -> None:
        assert self.audio is not None
        pb = self.audio.playback
        if pbgen is not None:
            pb.write(samples, gen=pbgen)  # dropped under the buffer lock if a clear() happened since
        else:
            pb.write(samples)


def _tool_summary(name: str, inp: dict[str, Any]) -> str:
    """One short speakable line: no paths, no command text (those are on screen)."""
    if name == "Bash":
        return "run a shell command"
    if name in ("Write",):
        return "create or overwrite a file"
    if name in ("Edit", "MultiEdit", "NotebookEdit"):
        return "edit a file"
    return f"use the {name} tool"



def _norm_sentence(s: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in s).split())
