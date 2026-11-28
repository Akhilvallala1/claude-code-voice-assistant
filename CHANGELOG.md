# Changelog

## 0.1.0 (unreleased)

- First version of `claude-talk`: hands-free two-way spoken sessions with Claude Code on a subscription, plus a `/talk` slash command (`claude-talk install-command`).
- Local sherpa-onnx speech stack with auto-download (~135 MB for defaults): Silero VAD (350 ms endpoint), **moonshine-base-en** STT, **piper-lessac-medium** TTS, 4 threads per model, prewarm at startup.
- Optional engines: moonshine-tiny-en, whisper-tiny/base-en, opt-in `--stt streaming-zipformer` (tail-padding bug that dropped the last word fixed, with a regression test), piper-amy-low, kokoro-en, ten-vad.
- Claude Agent SDK brain with one persistent session, plus `claude -p` stream-json fallback (`--brain cli`). Default permission mode `plan` (read-only).
- Barge-in (~300 ms of speech after a 1 s grace) with WebRTC AEC3 echo cancellation (livekit wheel), `--headphones` to skip. Words cut off by an early endpoint are prepended to the next utterance.
- `<spoken>` summary protocol with stricter prompt, streaming sentence splitter with 40-char first-clause flush, backup speech filter, tool status lines.
- Headless `--text`, `--wav`, `--out-wav`, `--fake` modes; `models`, `devices`, `doctor`, `install-command`, `bench` subcommands; `scripts/e2e_wav.py` end-to-end latency harness.
- Measured end of speech to first audio (8 vCPU CPU-only, 10 turns): median 1614 ms, p90 1799 ms. This misses the 1.0 to 1.5 s target; Claude's response time is about 1 s of it. See docs/BENCHMARKS.md.
