# Design decisions

Status key: **measured** = numbers observed on the dev box. **provisional** = chosen on published size/architecture, still to be measured in the end-to-end stage.

## 1. One local Python process, sherpa-onnx for VAD, STT and TTS

sherpa-onnx ships pip wheels for Linux/macOS/Windows with VAD, offline ASR and TTS in one dependency, and its models are published as GitHub release assets. No cloud speech, no OpenAI/Apple dependency. We did not need to deviate from it.

## 2. Models (official sherpa-onnx release assets; size and sha256 from the GitHub releases API)

**Measured** on an 8 vCPU x86_64 box, CPU only. The full tables are in [BENCHMARKS.md](BENCHMARKS.md).

| role | default | alternatives | data behind the choice |
|---|---|---|---|
| VAD | `silero_vad.onnx` (v5, 0.6 MB) | `ten-vad.onnx` | standard, tiny, sherpa native. Ran on real speech (models test). |
| STT | **`moonshine-base-en`** (quantized 2026-02-27, 111 MB) | moonshine-tiny-en, whisper tiny.en/base.en, `streaming-zipformer` (Kroko 2025-08-06, 57 MB), streaming-zipformer-20m | 2.4% WER and 42 ms after the endpoint (4 threads). In e2e, 1 error in 16 turns. Tiny is 15 ms faster but has 6.2% WER and misheard "two plus two". Whisper tiny is accurate but about 120 ms. The streaming zipformer wins the synthetic bench (0 to 1.7% WER, 26 ms) but dropped first words in 2 of 10 e2e turns. Its 15 ms gain is noise next to the roughly 1 s that Claude takes, so it is opt-in (`--stt streaming-zipformer`). |
| TTS | `piper-lessac-medium` int8 (22.05 kHz) | piper-amy-low (16 kHz), kokoro-int8-en-v0_19 | Short-sentence first chunk is about 200 to 240 ms with 4 threads. amy-low is only 5 to 30 ms faster at lower quality. Kokoro is slower than real time on this CPU (RTF 0.9 to 1.5) and unusable live. |
| threads | 4 per model (`--threads`) | 1, 2 | 4 threads vs 2: TTS 25 to 30 ms faster, STT 15 ms faster. |

**sherpa-onnx is pinned to `<2`.** sherpa-onnx 2.0 removed its built-in espeak-ng text frontend (for licensing reasons). With 2.0.3, Piper and Kokoro silently return 0 samples for text input. 1.13.8 works. `SherpaTTS` now refuses to start on 2.x with a clear message, and raises if a synthesis yields no audio. Supporting 2.x would need an external (GPL) phonemizer or lexicons.

Layouts confirmed with the real archives: moonshine 2026 is `encoder_model.ort` + `decoder_model_merged.ort` + `tokens.txt`. Whisper is `<name>-encoder.int8.onnx` etc. (int8 is preferred). The zipformers are `encoder/decoder/joiner(.int8).onnx`. Piper is `<voice>.onnx` + `tokens.txt` + `espeak-ng-data`. Kokoro is `model.int8.onnx` + `voices.bin`. The downloader fetched and verified all 11 assets with no bugs. Streaming STT is fed audio while the user speaks (`begin/feed/end`) and needs about 1.2 s of tail padding (1.5 s is used) or it drops the last word.

## 3. Echo cancellation: `livekit` wheel (`livekit.rtc.AudioProcessingModule`, WebRTC AEC3)

| candidate | outcome |
|---|---|
| `aec-audio-processing` | sdist only (needs a C++ toolchain at install). Rejected. |
| `webrtc-noise-gain` | binary wheels, but noise suppression and AGC only, no AEC. Rejected. |
| `pyaec` | linux-only `py3-none` wheel with a bundled .so, small project. Rejected on portability. |
| speexdsp bindings | no maintained cross-platform wheel found. |
| **`livekit`** | prebuilt wheels for manylinux x86_64, macOS arm64 and win_amd64 (checked with `pip download --platform`). Exposes WebRTC APM with AEC3, `process_reverse_stream`, `process_stream`, `set_stream_delay_ms`, at 10 ms and 16 kHz. **Chosen.** |

**Measured** (synthetic): white-noise reference, echo = 0.5 x reference delayed 40 ms. Residual RMS went from 1500 to 6 (int16 scale), about 48 dB attenuation after convergence. The unit test requires more than 20 dB.

Reference path: the output callback pushes **exactly the block it wrote** to the device, linearly resampled to 16 kHz, into a `ReferenceBuffer`. Each 10 ms mic frame is paired with one popped reference frame. The measured PortAudio in+out latency is passed to `set_stream_delay_ms`, and `--aec-ref-offset-ms` adds a fixed reference delay if needed. Costs: livekit pulls in protobuf and aiofiles. If the import fails at runtime we warn and continue without AEC (barge-in then needs headphones).

## 4. Brain: Claude Agent SDK `ClaudeSDKClient`, one session

`include_partial_messages=True`. The system prompt uses the `claude_code` preset with our spoken rules **appended**, so Claude Code's own prompt is kept. The client is connected once at session start and kept warm. Text comes from `content_block_delta/text_delta`. A full `AssistantMessage` text is only used when no deltas arrived in that message (to avoid double rendering). Sub-agent streams (`parent_tool_use_id`) are never spoken. A result of `error_during_execution` is treated as interrupted, not fatal. `ANTHROPIC_API_KEY` is removed from the environment so the subscription is used.

Fallback `--brain cli` runs `claude -p --output-format stream-json --include-partial-messages --verbose --resume <id>` once per turn. Interrupt sends SIGINT (terminate on Windows) and drains stdout. The parser is tested against a recorded, sanitized sample (`tests/fixtures/cli_stream_sample.jsonl`).

## 5. `<spoken>` protocol and `--speak-position`

- `end` (default, as decided): Claude writes its full answer, then a 1-3 sentence `<spoken>` summary. The summary describes what actually happened, but the voice starts only after the whole reply has streamed, so on long or tool-heavy answers the first audio arrives late.
- `start`: Claude opens with the spoken line before tools and details. First audio comes much sooner on long replies, but the line is said before the work, so it can only state intent.

The tag parser ignores tags inside fenced or inline code and handles tags split across deltas. If no tag arrives, a backup filter strips code, paths, URLs and markdown and speaks at most 3 sentences, or says "I replied on screen."

## 6. Turn taking

The state machine is pure and clock-driven (`turn.py`). Defaults: endpoint **350 ms** (measured: 250 ms split 2 of 15 synthetic sentences, 300 ms and above split none; 350 leaves a margin because real people pause longer), start 120 ms, barge-in 300 ms of sustained speech, 1.0 s grace at the start of each reply. Barge-in is also allowed while thinking. After a barge-in the new utterance is released only after the brain has drained to its ResultMessage. When barge-in happens after the brain already finished (audio still playing), there is nothing to interrupt and only playback stops.

Push-to-talk is a terminal **toggle** (Enter to start, Enter to send). A portable "hold key" needs raw keyboard access, which a plain terminal does not give.

## 7. Misc

- argparse (no extra dependency). No subcommand is named "voice". The `/talk` slash command launches `claude-talk talk` in the background through Bash.
- `rich` is an optional extra and is not used yet. Output is plain text.

## 8. Latency decisions (stage 3, measured, see BENCHMARKS.md)

- End-of-speech to first audio with the final defaults: median 1614 ms, p90 1799 ms (10 real turns: 4 cold, 6 warm). Of that, about 660 ms is ours (350 endpoint, 47 STT, about 240 TTS, about 5 output) and about 970 ms is Claude, from the request until the spoken sentence is complete. The 1.0 to 1.5 s target was not met.
- Kept: stricter prompt (a short answer is only the `<spoken>` tag; no "plan" chatter in plan mode), endpoint 350 ms, 4 threads, model prewarm at startup, SDK connected before listening, first clause flush for long first sentences (40 chars).
- Neutral, kept as options: `--speak-position start`, `--tts piper-amy-low`, `--stt streaming-zipformer`, `--model haiku|sonnet` (no time-to-first-token difference observed).
- Rejected: canned acknowledgement, a warm-up query to Claude, word-level first-chunk splitting (prosody), moonshine-tiny (accuracy).
- Robustness fixes made while measuring:
  - Audio after the endpoint is no longer appended to an utterance while an interrupted reply drains.
  - An interrupted turn that does not drain within 8 s is abandoned and the brain reconnects to the same session id.
  - Turns that are barged in during playout are still logged.
  - If the user keeps talking right after a premature endpoint (before any reply audio), the earlier words are prepended to the next utterance.
- `--brain cli` works for real but adds about 800 ms per turn, because each turn spawns a `claude -p` process. The SDK brain is the default.
- Python range is `>=3.10,<3.15`. On PyPI (checked 2026-11-28), sherpa-onnx 1.13.8 ships cp310 to cp314 wheels for macOS arm64, Linux x86_64 and Linux aarch64 and no cp315 wheel; the other dependencies are py3-none wheels or have wheels across that range. The cap is `<3.15` rather than `<3.14` because 3.14 wheels exist on all three platforms.

## 9. Turn gates after the first macOS run (0.1.1)

- Problem: with min speech 120 ms and immediate barge-in, breaths and short fillers became turns ("Okay", "And?", "Sales") and stopped tools and replies before STT had even run.
- Barge-in is now two-phase. VAD only pauses playback. The brain is interrupted after the transcript passes `gate_transcript` (3+ words, or 2+ starting with stop/wait/no/cancel). A rejected transcript resumes playback with no new grace window.
- Endpoint 600 ms: on the capture bench (48 utterances, 6 voices, 48 kHz noisy stereo, 0.45 s mid-sentence pause) 350 ms split 12/48 utterances and 600 ms split 0/48. That costs about 250 ms of latency. If a pause is longer, the earlier words are still carried into the next request.
- STT stays `moonshine-base-en`. Capture bench WER with the new path: moonshine-base 3.6% (decode median 31 to 143 ms, under load), moonshine-tiny 3.7%, whisper-tiny 8.6%, whisper-base 5.4% (144 to 420 ms). The old settings gave moonshine-base 6.1%. The cached models are accurate enough, so no larger model was downloaded.
- Gain normalization helps whisper (base: 26.9% without it, 5.4% with it) and is neutral for moonshine (2.9% vs 3.6%, within noise on 48 clips). It stays on.
- Speak once: tag content is held until the turn ends and only the last tag is spoken. The cost is that speech no longer starts while the tag is still streaming. With the default speak position `end`, the tag is the last thing in the reply, so the delay is small.

## 10. Self-echo guard and summary-only speech (0.1.2)

- Problem: on a MacBook with `--headphones` (AEC off) but the built-in speakers, the mic heard Claude's spoken summary and STT turned it into user turns ("Fail as your privacy." for "Veil is your privacy firewall"), which Claude answered aloud, which was heard again: a loop. Only the last `<spoken>` tag was spoken; the long markdown body was only on screen.
- Fix 1, `text/echo.py`: a rolling window (30 s, counted from the end of playback, plus a 1.5 s tail) of every string sent to TTS. A transcript is echo if max(whole-string ratio, mean of best-window `SequenceMatcher` ratio and in-order fuzzy token recall) >= 0.65. In-order recall inside a window was chosen over plain bag-of-words recall because follow-ups reuse words ("How does it mask the screenshots?" scored 0.74 with bag-of-words, 0.59 now). The four real Mac phrases score 0.80 to 1.0; real follow-ups 0.38 to 0.59. No new dependency. End phrases bypass the guard.
- Barge-in candidates get a second, acoustic signal: own-voice echo stops when playback pauses, a real user keeps talking. If there is under 100 ms of speech from 400 ms after the pause, it is echo: with AEC on this also needs a text match >= 0.4, with AEC off (`--headphones`) the acoustic signal alone decides, because mid-playback fragments like 'D. fire wolfer' (for 'privacy firewall') score 0.28. Cost with AEC off: a barge-in that ends within about 0.4 s of the pause is ignored and playback resumes; say it again or say more. While Claude is audible (or within the tail) the text threshold is 0.55 instead of 0.65. Found by `scripts/sim_echo.py`: mid-playback echo is fragmentary ('And spilled for the man.', score 0.53) and slipped past text matching alone.
- Fix 2: `--headphones` with an output named like built-in speakers re-enables AEC with a warning; `--force-headphones` overrides. Unknown device names never warn.
- Fix 3: the tag is mandatory and sanitized; at most 3 sentences from a tag, 2 from the backup filter.
- Limit: a user who deliberately repeats Claude's last sentence within 30 s is ignored; rephrasing works.

## 11. Echo timing, confirmations and /talk (0.1.3, QA round 2)

- Echo needs two things: timing (speech onset during real playout or within 0.7 s of the last played frame; playout times come from `PlaybackBuffer.read`, in the session clock, shifted by the PortAudio DAC lead) and evidence (AEC off: text match against what was played, or speech that stops when playback pauses; AEC on: AEC residual < 0.15 x far-end reference around the onset, or the post-pause stop). Text similarity is never used with AEC on. Measured in the loopback sim: the sim's AEC3 converges poorly (residual/mic 0.5-1.1), so the residual ratio alone does not separate echo from a user; the post-pause signal catches those echoes, and a user who keeps talking is accepted. On hardware with a converged AEC3 (residual < -20 dB) the residual gate is the primary signal; the 0.15 threshold is conservative so quiet users talking over Claude are not dropped. Hardware calibration is still pending.
- Confirmation answers are never echo-filtered once their question's last frame has played, and are only accepted from speech that started after that. Only "yes, do it" (optionally "please") confirms; since R3-03 a bare "yes"/"yeah"/"go ahead"/"confirm" cancels (fail closed), and the question states a coarse risk class.
- `/talk` uses `claude-talk from-talk --cwd DIR`; because Claude Code's allowed-tools rule is a prefix match, the subcommand itself rejects every other argument. Under `CLAUDECODE` all bypass flags are refused with no TTY override (owner decision, stricter than QA's suggestion).
- NF-15 triage: the QA FAIL was the criterion, not the product. In the failing run the barge check began at 51.48 s while only the "On it." tool cue was playing, playback was paused, the reply's three sentences were enqueued at 52.05 s and synthesized into the PAUSED buffer (nothing audible), and the third sentence's synthesis started at 53.60 s and had its chunk dropped after the barge-in was accepted at 53.94 s. The criterion compared the synthesis START with the interrupt time, so it counted a correctly discarded in-flight sentence of the interrupted turn. It now compares the drop time, and additionally fails if any playout burst starts inside a barge check.
- CT-08 remains open: no macOS hardware here; needs a `--debug-log` run on a Mac that reproduces the 8 s hang.

## 12. Near-end (quiet user) detection with AEC on (R3-04, 0.1.4)

AEC3's non-linear suppressor removes much of a quiet user's voice during double talk, so the VAD on its output
rarely saw a 300 ms run and STT got garbled text. We run a linear echo model (`audio/nearend.py`, PBFDAF,
~0.2 ms per 10 ms frame) on the same frames and use its residual (mic minus linear echo estimate) for a second
VAD during playback and for the barge-in candidate's STT. Measured (offline and on captured harness frames):
the residual keeps the user (correlation with the clean user > 0.9 even 16 dB under the echo) and gives
correct transcripts where AEC3 output gives none. Its in-playback discrimination is weak: the residual/echo
ratio separates a -10 dB user from echo by only ~5-7 dB, and clock drift between output and input (the FIFO
reference loses a frame every few seconds) makes the model leak echo for ~1 s after each shift. Reference
coherence (mic vs echo estimate) is equivalent to that ratio, and residual-vs-echo coherence did not separate
drift from a talker. So the near-end path is only a trigger and a better STT signal; the decision keeps the
R3-04 rule (echo = looks-like-echo AND (text match OR stopped)). What made it robust: "post-pause speech" is
counted only once the reference has been silent for 0.4 s (per frame, sample-aligned) and the near-end VAD is
restarted after the echo leaves (Silero otherwise holds "speech" for 100-500 ms of pure noise).

