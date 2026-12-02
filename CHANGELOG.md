# Changelog

## 0.1.4 (unreleased)

QA round 3 (b32127b) fixes:

- R3-01: inside Claude Code (`CLAUDECODE` set) `claude-talk talk` is refused entirely (exit 2, points to `from-talk --cwd <dir>`). `check_mode_safety` also bans `--brain cli`, a non-default `--claude-cli`, `--allowed-tools`, `--disallowed-tools`, `--resume` and `--allow-network-tools` there. `talk`, `from-talk`, `doctor` and `install-command` warn about an installed `talk.md` (in `~/.claude/commands`, `./.claude/commands` or the cwd's) that differs from this version's; `install-command` does not overwrite it without `--force`.
- R3-02: `/talk` (`from-talk`) disables WebFetch and WebSearch (`disallowed_tools`) and the PreToolUse hook denies every network tool including `mcp__*`. In plain `talk` plan mode the hook asks before WebFetch/WebSearch/MCP ("Claude wants to use the network."); `--allow-network-tools` skips that (refused inside Claude Code). WebSearch is no longer treated as read-only.
- R3-03: only "yes, do it" (optionally "please") confirms a tool or a slash command. A bare "yes", "yeah", "yes sir", "go ahead" or "confirm" cancels with "Say yes, do it to confirm. Cancelled." The question names a coarse risk class (delete files, use the network, git push, install packages, change files, run a command), never a path or the command.
- R3-04: AEC on: the echo decision no longer vetoes on energy alone. The residual is normalised by the pre-AEC mic energy and is one vote: echo needs low residual AND a text match (strong if speech continued after the pause) or the post-pause stop signal. When AEC is not cancelling, AEC-off style text checks apply, never vetoing an interrupt word.
- R3-05: AEC off: speech that starts after a 180 ms or longer silence gap past the last played frame is the user, even if it repeats Claude's words.
- R3-06: the `claude -p` child gets SIGINT reset to default (a background parent hands down SIG_IGN).
- R3-07: `from-talk` takes only model, TTS/STT model and voice settings, spoken commands and audio devices from config/env. Content logging, latency log, kept audio and debug log are forced off.
- R3-08: slash answers are checked against their own utterance's onset. R3-09: a confirmation question that never played accepts no answer.
- R3-10: user and project custom commands are scanned for shadows of built-ins (e.g. a user `review.md`); such a command needs confirmation.
- R3-11: CI permissions `contents: read`, 20 min timeouts, SHA-pinned actions, concurrency with cancel-in-progress, push builds only on main.
- R3-12: tests for the above. R3-13: AEC off, an interrupt word in the first five words of a barge-in counts and the echo prefix before it is dropped.
- R3-04 (near-end detection): AEC on, a small linear echo model (partitioned-block frequency-domain adaptive filter, 200 ms, `audio/nearend.py`) runs next to AEC3 on the same mic/reference frames. During playback a frame is also speech when a second VAD hears it in mic minus the linear echo estimate and that residual is within 12 dB of the echo estimate (150 ms). A barge-in candidate is transcribed from that linear residual (raw mic once playback is paused) instead of AEC3's suppressed output. Post-pause speech counts only once the far-end reference itself has been silent for 0.4 s (sample-aligned, immune to event-loop lag), and the near-end VAD is restarted 200 ms into that silence so its hangover from the echo is not counted. With continued post-pause speech, a text match needs the full echo threshold (0.65). Headphones / no-AEC paths are unchanged.
- CT-08 (8 s hang on macOS) is still OPEN: it needs a Mac run with `--debug-log`.

## 0.1.3 (unreleased)

QA round 2 (b763910) fixes:

- Echo guard redesign (NF-01, NF-02): a transcript is echo only if its speech ONSET overlapped real playout (`PlaybackBuffer.bursts` / `last_played_time`, taken when samples leave the buffer) or began within 0.7 s (was 1.5 s) after the last played frame, AND it matches: AEC off, recently played text (or speech that stopped when playback paused); AEC on, never text, but a weak AEC residual relative to the far-end reference (< 0.15) or speech that stopped when playback paused. After playout + tail the text window no longer applies: "Yes, run the tests now." is sent.
- Confirmations (NF-03, NF-04, NF-08, CT-13): one slot per request, asked one at a time (asyncio.Lock); an answer counts only if its speech began after THAT question finished playing. Only "yes, do it" / "yes" / "confirm" / "go ahead" (+ "sir"/"please") confirm; "okay", "sure", "yeah", "yep", "yup", "ok" never do. Unanswered after 20 s: "Cancelled." and deny / drop. Cleared on barge-in or a new turn. The no-AEC interrupt-word gate stays on during the question's playout. A spoken "yes, do it" now allows the tool by voice.
- `/talk` hardening (CT-11, NF-06): new `claude-talk from-talk --cwd DIR` (accepts nothing else; plan mode, no project settings, confirmation on, continues the last conversation). talk.md runs exactly that, no `$ARGUMENTS`, no argument-hint. With `CLAUDECODE` set, `--project-settings`, `--no-confirm-tools`, `--allow-unsafe-mode-from-talk`, `--i-understand-voice-risk` and non-plan modes are refused (exit 2, one line, no override). A project command that shadows `/review` etc. needs confirmation.
- NF-05: allow-listed slash commands with spoken arguments need confirmation. NF-09: a lone "review"/"simplify" is a normal request; an unavailable command sends your words to Claude. NF-11: "slash add-dir /" keeps the path.
- NF-07/NF-17: every tool except read-only ones (Read, Grep, Glob, LS, WebSearch, TodoWrite, NotebookRead) is confirmed (MCP, WebFetch, Task included); the hook matches all tools, is created before the brain (`ConfirmGate`, unbound = deny) and `build_options` refuses to run without it outside plan mode.
- NF-10: STT seam de-duplication needs 2+ matching words. NF-12: AEC on unless the output looks like headphones (or `--force-headphones`). NF-13: "I only caught the first 30 seconds." NF-14: "Still working" after 30 s, abandon after 120 s (was 90 s / 600 s). CT-19: paths keep the sentence period; inline commands become "a command".
- NF-15: `scripts/sim_session.py` cut-off criterion compares the time a chunk was dropped (not when synthesis began) and now also fails if any audio starts during a barge-in check. NF-16: CI runs `mypy src`.
- R3-04 (near-end detection): AEC on, a small linear echo model (partitioned-block frequency-domain adaptive filter, 200 ms, `audio/nearend.py`) runs next to AEC3 on the same mic/reference frames. During playback a frame is also speech when a second VAD hears it in mic minus the linear echo estimate and that residual is within 12 dB of the echo estimate (150 ms). A barge-in candidate is transcribed from that linear residual (raw mic once playback is paused) instead of AEC3's suppressed output. Post-pause speech counts only once the far-end reference itself has been silent for 0.4 s (sample-aligned, immune to event-loop lag), and the near-end VAD is restarted 200 ms into that silence so its hangover from the echo is not counted. With continued post-pause speech, a text match needs the full echo threshold (0.65). Headphones / no-AEC paths are unchanged.
- CT-08 (8 s hang on macOS) is still OPEN: the root cause needs a Mac run with `--debug-log`.

## 0.1.2 (unreleased)

- Self-echo guard in every mode, including `--headphones` / AEC off: transcripts that fuzzy-match what Claude spoke in the last 30 s (plus a 1.5 s tail after playback) are ignored as `(echo)`, are never sent to Claude and never interrupt it; a paused reply resumes. End phrases are never treated as echo. Barge-in candidates that go silent as soon as playback pauses are also treated as echo (the speaker stopped, a real user keeps talking). Fillers keep their filler reason. Stdlib only (difflib + fuzzy token matching). Fixes a feedback loop on a MacBook with `--headphones` on the built-in speakers ("Fail as your privacy." was Claude's own summary).
- `--headphones` on built-in speakers ("MacBook Pro Speakers", "Built-in Output", ...) now warns and turns AEC back on. `--force-headphones` keeps it off (with a shorter warning). `doctor` warns about built-in speakers too.
- Only a short summary is spoken: the `<spoken>` tag is now mandatory in the prompt and must be 1 to 3 plain sentences. Tag content is sanitized (tables, code, headings, lists removed) and capped at 3 sentences. Backup speech (no tag) is capped at 2 sentences (was 3).
- New `scripts/sim_echo.py`: speaker-to-mic loopback sim on the real VAD/STT/TTS.
- QA review fixes (CT-01 to CT-25):
  - Echo: the echo score also matches a prefix or substring of a played sentence. Without AEC, a hands-free barge-in must start with an interrupt word ("stop, ...") and needs 500 ms of speech. AEC backend failure is fatal in speaker mode (exit 2 with an install hint) unless `--headphones --force-headphones`. LISTENING is held for the output latency plus 300 ms after playout. AEC reference is aligned by time when timestamps exist, `clear()` keeps alignment, the frame queue is bounded and drops are counted.
  - STT: audio longer than 8 s is transcribed in chunks (8 s windows, 0.5 s overlap, split at low-energy points), because moonshine returned empty text for 10 s and longer. Empty STT for detected speech prints `[stt: no text]` and says "Sorry, I didn't catch that."
  - "Stop" / "cancel" / "never mind" during THINKING or SPEAKING interrupts **without re-sending** the previous request and says "Okay, stopped." One-word interrupt words work in barge-in. A merge with the previous request is shown as `[merged with previous request]`.
  - Security: project settings (and their hooks) are no longer loaded by default (`setting_sources=["user"]`); opt in with `--project-settings`, which warns about hooks. Spoken confirmation before Bash/Write/Edit outside plan mode. `bypassPermissions` from voice needs `--i-understand-voice-risk`. `/talk` only allows `claude-talk talk --cwd ...` and refuses non-plan modes unless `--allow-unsafe-mode-from-talk`. `ANTHROPIC_API_KEY` is filtered via the SDK env option instead of being popped from the process env.
  - `talk.md` installs from the GitHub URL (`pipx install --python python3.12 git+https://github.com/Akhilvallala1/claude-code-voice-assistant`), not the unregistered PyPI name; `/talk` continues the previous session in the current directory. Both copies are identical (tested).
  - Spoken slash commands: "run code review" / "simplify" / "slash review" run a fixed read-only allow-list; other, custom or dangerous commands (clear, compact, logout, init, project commands) need spoken confirmation.
  - Reliability: CLI brain keeps an interrupt that arrives before spawn, runs `claude -p` in its own process group and kills it on stop/exit (no orphans). Every reply ends in `on_reply_finished`/`on_drain_complete` even on errors (`[error] ...`); THINKING watchdog ("Still working. Say stop to cancel."); playout watchdog; `--debug-log`.
  - Privacy: latency log is timings only by default (`--log-content` to add text), mode 0600, size-capped.
  - Small: `--version` from package metadata; one-line exit 2 for missing PortAudio / bad wav; Ctrl-C in `--text` exits within 1 s; temp audio dir removed unless `--out-wav`/`--keep-audio`; FakeSTT says "list the files please"; paths, URLs and tokens are not read aloud; stale playback writes dropped by generation; sha256 pinned for every model (unpinned downloads refused); dependency upper bounds, Python 3.14 in CI, mypy for session.py and turn.py.

## 0.1.1 (unreleased)

- `requires-python` is now `>=3.10,<3.15`. sherpa-onnx 1.x has no wheels for Python 3.15, so pipx/uv on a too-new default Python fell back to a source build that failed with `cmake` not found.
- README Quickstart installs from GitHub with a pinned Python 3.12 (`pipx install --python python3.12 git+...`), plus a short install troubleshooting note.
- `claude-talk doctor` fails on Python outside 3.10 to 3.14 and prints the fix.
- Fixes from the first real macOS run (junk turns, interrupted tools, double speech):
  - Two-phase barge-in: speech while Claude talks or works only **pauses** playback. Claude is interrupted only after the transcript passes the gate; fillers resume playback and are dropped.
  - Transcript gate on every voice turn: empty, filler-only ("and?", "okay", "so?", "and you", "thank you") and 1-word transcripts are ignored. A barge-in needs 3+ words, or 2+ starting with stop/wait/no/cancel. End phrases always pass.
  - Defaults: min speech 300 ms (450 with `--headphones`), barge-in 300 ms (500 with `--headphones`), endpoint 600 ms (was 350, which split natural pauses), pre-roll 400 ms (was 250). The utterance start also reaches back over short gaps so a leading "Stop," is kept.
  - Mic capture opens the device at its native rate (often 48 kHz), averages channels, low-pass filters and resamples to 16 kHz. Quiet utterances get up to 12 dB of gain before STT.
  - Only the last `<spoken>` tag of a turn is spoken, once. Backup speech never runs when a tag was found or speech was already queued. Repeated sentences are dropped.
  - Spoken tool announcements are off by default (`--tool-status` to enable). `[tool: X]` is still shown.
  - No blank `Claude:` line. `[interrupted]` is printed only if a reply had started.
  - A missing `--cwd` prints one line and exits 2. A failed connection to Claude Code prints one line with a login hint instead of a traceback.
  - New `scripts/sim_session.py` (multi-turn real pipeline sim with fillers) and `scripts/stt_capture_bench.py`.

## 0.1.0 (unreleased)

- First version of `claude-talk`: hands-free two-way spoken sessions with Claude Code on a subscription, plus a `/talk` slash command (`claude-talk install-command`).
- Local sherpa-onnx speech stack with auto-download (~135 MB for defaults): Silero VAD (350 ms endpoint), **moonshine-base-en** STT, **piper-lessac-medium** TTS, 4 threads per model, prewarm at startup.
- Optional engines: moonshine-tiny-en, whisper-tiny/base-en, opt-in `--stt streaming-zipformer` (tail-padding bug that dropped the last word fixed, with a regression test), piper-amy-low, kokoro-en, ten-vad.
- Claude Agent SDK brain with one persistent session, plus `claude -p` stream-json fallback (`--brain cli`). Default permission mode `plan` (read-only).
- Barge-in (~300 ms of speech after a 1 s grace) with WebRTC AEC3 echo cancellation (livekit wheel), `--headphones` to skip. Words cut off by an early endpoint are prepended to the next utterance.
- `<spoken>` summary protocol with stricter prompt, streaming sentence splitter with 40-char first-clause flush, backup speech filter, tool status lines.
- Headless `--text`, `--wav`, `--out-wav`, `--fake` modes; `models`, `devices`, `doctor`, `install-command`, `bench` subcommands; `scripts/e2e_wav.py` end-to-end latency harness.
- Measured end of speech to first audio (8 vCPU CPU-only, 10 turns): median 1614 ms, p90 1799 ms. This misses the 1.0 to 1.5 s target; Claude's response time is about 1 s of it. See docs/BENCHMARKS.md.
