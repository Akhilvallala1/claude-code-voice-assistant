# claude-talk

**Talk to Claude Code out loud, and hear it answer.** A hands-free, two-way spoken assistant for people on a Claude Code **subscription** (no API key). You speak, Claude Code works in your repo, a short spoken summary plays back, and you can interrupt it mid-sentence.

> **Not** Claude Code's built-in `/voice` dictation. Dictation turns speech into typed input. `claude-talk` is a full conversation: speech in, speech out, barge-in included. Run it as `claude-talk` in a terminal or `/talk` inside Claude Code.

<!-- ![claude-talk demo](docs/demo.gif) -->
_Demo recording coming soon._

- **Local speech stack** ([sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), CPU is enough): Silero VAD, Moonshine STT, Piper TTS.
- **Your subscription as the brain**: one persistent Claude Agent SDK session, streamed replies. When you finish it prints `claude --resume <id>` so you can keep going in the terminal.
- **Barge-in on laptop speakers**: WebRTC echo cancellation, so it does not hear itself.
- **Speaks only what is worth hearing**: Claude ends each reply with a `<spoken>` summary. Only that is read aloud, never code or file paths. The full answer stays on screen.

## Quickstart

```bash
# macOS: brew install python@3.12
# Linux: sudo apt install libportaudio2   (and use a 3.10–3.14 Python)
pipx install --python python3.12 git+https://github.com/Akhilvallala1/claude-code-voice-assistant
# or: uv tool install --python 3.12 git+https://github.com/Akhilvallala1/claude-code-voice-assistant
claude-talk doctor                           # audio devices, models, echo cancellation, Claude login
claude-talk models fetch                     # optional: pre-download defaults (~135 MB)
claude-talk --cwd ~/my/project               # start talking
```

You need a working Claude Code login (run `claude` once and log in), or `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token` on headless machines. (On macOS, `doctor` cannot see keychain logins and may warn even when you are logged in. macOS is supported by the dependencies but less tested than Linux.) `ANTHROPIC_API_KEY` is removed from the Claude session so you are never billed per token by accident.

Say **"goodbye"**, **"end talk"** or **"stop talking"** to finish, or press Ctrl-C.

```bash
claude-talk --headphones                 # headphone VAD timings; AEC is off only if the output looks like headphones
claude-talk --headphones --force-headphones  # keep AEC off whatever the output device
claude-talk --resume <session-id>        # talk inside an existing Claude Code session
claude-talk --continue                   # continue the most recent session in --cwd
claude-talk install-command [--project]  # installs the /talk slash command
```

### Troubleshooting install

If install fails with `cmake not found`, a sherpa-onnx source build, or "Failed to build sherpa-onnx", pipx/uv picked an unsupported Python (3.15+ has no sherpa-onnx 1.x wheel). Install CPython 3.12 and pass `--python python3.12` (pipx) or `--python 3.12` (uv). Supported range: Python 3.10 to 3.14 inclusive.

## How it works

```mermaid
flowchart LR
    Mic[Mic] --> AEC[WebRTC AEC]
    AEC --> VAD[Silero VAD<br/>600 ms endpoint]
    VAD --> STT[Moonshine STT]
    STT --> SDK[Claude Agent SDK<br/>persistent session]
    SDK -->|streamed text| Split[spoken summary<br/>sentence splitter]
    Split --> TTS[Piper TTS]
    TTS --> Spk[Speaker]
    Spk -. echo reference .-> AEC
    VAD -. barge-in: speech during playback .-> TTS
```

Playback is fed back to the echo canceller as a reference. Barge-in is two-phase: if you speak for about 300 ms while Claude is talking or working (500 ms with `--headphones`, after a 1 s grace at the start of each reply), playback **pauses** and your words are transcribed. Only a real request (2+ words, not a filler like "okay", "and?", "so?") stops playback and interrupts Claude. Fillers and noise are ignored and the reply resumes where it paused. The same transcript gate applies to every turn.

Echo guard: a transcript is treated as Claude's own voice only if its speech started while Claude was actually playing or within about 0.7 s after the last played sample, AND (AEC off) it matches what Claude just said, or (AEC on) the echo-cancelled residual is weak relative to the playback / the speech stopped when playback paused. Anything you say later is always yours, even if it repeats Claude's words. AEC is on by default unless the output device looks like headphones/AirPods (USB and Bluetooth speakers get AEC). Only the short `<spoken>` summary is ever read aloud; tables, code and the long on-screen answer are not.

The mic is opened at the device's native rate (often 48 or 44.1 kHz), downmixed to mono and resampled to 16 kHz with an anti-alias filter. Each utterance keeps 400 ms of audio from before speech was detected, and quiet utterances get up to 12 dB of gain before STT. Tool use is shown on screen as `[tool: Bash]`; spoken tool announcements are off unless you pass `--tool-status`. Claude speaks only the last `<spoken>` summary of each turn, once.

## Latency (measured, not promised)

End of speech to first audio, final defaults, 10 turns (4 cold + 6 warm) on an 8 vCPU x86_64 box, CPU only. Input wavs were fed in real time, and the 350 ms endpoint wait is included. These numbers predate 0.1.1, which raised the default endpoint to 600 ms so a natural pause does not split a sentence (about +250 ms).

| | median | p90 |
|---|---|---|
| **End of speech to first audio** | **1614 ms** | **1799 ms** |
| Our overhead (endpoint + STT + TTS + output) | 664 ms | 732 ms |
| Claude (request to first complete spoken sentence) | 966 ms | 1121 ms |

**The 1.0 to 1.5 s target is missed.** The 1614 ms above was measured with a 350 ms endpoint; with the current 600 ms default expect about 250 ms more. An independent QA run on a shared 8 vCPU CPU box measured about 2.5 s for a trivial question (haiku) and 7 to 9 s for turns that use tools. Claude's response time dominates. On the first tool use of a turn claude-talk says "On it." so a long tool turn is not silent. Full method, per-model STT/TTS numbers and every tuning experiment: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Reproduce with `claude-talk bench` and `scripts/e2e_wav.py`.

## Defaults

| part | default | alternatives |
|---|---|---|
| VAD | Silero VAD, 600 ms endpoint, 400 ms pre-roll | `ten-vad`, `--endpoint-ms` |
| STT | `moonshine-base-en` (~111 MB) | `moonshine-tiny-en`, `whisper-*`, `streaming-zipformer` (opt-in) |
| TTS | `piper-lessac-medium` (~21 MB) | `piper-amy-low`, `kokoro-en` (too slow on CPU) |
| Echo cancel | WebRTC AEC3 (livekit), on unless the output looks like headphones | `--force-headphones` to skip |
| Barge-in | two-phase: ~300 ms of speech (500 ms with `--headphones`) after a 1 s grace pauses playback; Claude is interrupted only if the words are a real request | `--barge-in-ms`, `--barge-in-grace-ms` |

Models download on first run into `~/.cache/claude-code-voice-assistant/models` (about 135 MB for the defaults).

## Configuration and safety

**Permission mode defaults to `plan`.** Claude can read and explain, but its own tools cannot edit files or run commands.

Project settings are **not** loaded by default: claude-talk only uses your user settings (`~/.claude/settings.json`). A cloned repo's `.claude/settings*.json` can define hooks, and Claude Code runs hooks even in plan mode, so loading them means running that repo's shell commands on every spoken prompt. `--project-settings` opts in (only for repos you trust); claude-talk then warns if the project defines hooks, and `claude-talk doctor` lists them.

Outside plan mode, every tool except read-only local ones (Read, Grep, Glob, LS) needs a spoken confirmation first. In plan mode, tools that can send data off the machine (WebFetch, WebSearch and any MCP `mcp__*` tool) still need one; `--allow-network-tools` (refused inside Claude Code) skips that. The question names a coarse risk class, never a path or the command: "Claude wants to delete files / use the network / git push / install packages / change files / run a command. Say yes, do it, or no." Only the two-word phrase "yes, do it" (optionally "please") confirms, said after the question has finished playing. A bare "yes", "yeah" (speech recognition often hears it as "Yes"), "yes sir", "go ahead" or "confirm" cancels the request with the hint "Say yes, do it to confirm. Cancelled." Spoken slash commands that need confirmation work the same way. Questions are asked one at a time and expire after 20 s ("Cancelled."). `--no-confirm-tools` turns this off in your own terminal.

`/talk` (inside Claude Code) runs exactly `claude-talk from-talk --cwd "$PWD"`: plan mode, user settings only, confirmation on, and no network tools (WebFetch, WebSearch and MCP tools are disabled). `from-talk` accepts no other flag, and when `CLAUDECODE` is set `claude-talk talk` is refused entirely (exit 2, pointing to `from-talk`). Run `claude-talk talk ...` in your own terminal for other settings. After upgrading, re-run `claude-talk install-command --force`: `talk`, `from-talk`, `doctor` and `install-command` warn when an installed `talk.md` (in `~/.claude/commands` or the project's `.claude/commands`) differs from this version's, because older ones pre-approve unsafe flags. `bypassPermissions` from voice also needs `--i-understand-voice-risk`. Saying "stop", "cancel" or "never mind" while Claude works or talks interrupts it and sends nothing.

Logs: `--latency` writes timings only (mode 0600, size-capped). `--log-content` adds transcripts and replies. `--debug-log FILE` writes state and timing events only.

> ⚠️ `acceptEdits` lets Claude **edit files** from voice requests without asking. `bypassPermissions` lets it edit files **and run any command** without asking. Speech recognition can mishear you. Only use these with version control, ideally in a throwaway checkout.

Precedence: CLI flags > `CCVA_*` env vars > `~/.config/claude-code-voice-assistant/config.toml` > defaults. Every variable is documented in [`.env.example`](.env.example). `claude-talk --help` lists all flags.

Test and headless modes: `--text` (type instead of speak), `--wav question.wav --latency` (wav as mic), `--out-wav reply.wav`, `--fake` (no models, no Claude).

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest            # fakes only: no models, no network, no audio hardware
pytest --run-models --run-live    # opt-in real model / real Claude tests
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DECISIONS.md](docs/DECISIONS.md).

## Credits

- [leomerida15/claude-live-voice](https://github.com/leomerida15/claude-live-voice): the hands-free Claude Code voice loop idea.
- [mbailey/voicemode](https://github.com/mbailey/voicemode): cross-platform install patterns.
- [kouhxp/cheap-im](https://github.com/kouhxp/cheap-im) and RoomKit: echo cancellation and barge-in approaches.

MIT licensed.
