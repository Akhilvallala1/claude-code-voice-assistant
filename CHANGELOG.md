# Changelog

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
