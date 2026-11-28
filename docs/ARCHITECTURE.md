# Architecture

```mermaid
flowchart LR
  mic[mic 16 kHz, 10 ms frames] --> aec[WebRTC AEC3]
  ref[ReferenceBuffer] --> aec
  aec --> vad[Silero VAD] --> sm[TurnStateMachine]
  sm -->|UtteranceEnded| stt[STT Moonshine] -->|transcript| sm
  sm -->|SendToBrain| brain[Brain: SDK / CLI / Fake]
  brain -->|text deltas| tag[SpokenTagParser] --> split[SentenceSplitter] --> q[TTS queue]
  brain -->|tool use| status[ToolStatusAnnouncer] --> q
  q --> tts[TTS Piper, streaming chunks] --> pb[PlaybackBuffer] --> spk[speaker]
  pb -->|exact samples written| ref
  sm -->|StopPlayback / InterruptBrain| pb
  sm --> brain
```

| module | role |
|---|---|
| `turn.py` | pure state machine IDLE/LISTENING/USER_SPEAKING/THINKING/SPEAKING/INTERRUPTING. Input: frame decisions + timestamps. Output: actions. |
| `session.py` | asyncio runtime that executes actions. STT and TTS run in their own worker threads, so synthesis of sentence N+1 overlaps playback of N. A generation counter discards stale audio after a barge-in. |
| `audio/io.py` | `SoundDeviceAudioIO`, `FileAudioIO` (`--wav`), `NullAudioIO` (`--text`/`--out-wav`), `PlaybackBuffer` |
| `audio/aec.py` | `ReferenceBuffer`, `WebRtcEchoCanceller`, `NullEchoCanceller` |
| `speech/` | `VAD`/`STT`/`TTS` protocols, sherpa implementations, fakes |
| `brain/` | `Brain` ABC, `SdkBrain`, `CliBrain` + `StreamJsonParser`, `FakeBrain` |
| `text/` | sentence splitter, `<spoken>` parser + backup filter, tool status |
| `models.py` | registry, download (size + sha256 check, safe atomic extract), file discovery |
| `latency.py` | per-turn marks speech_end through first_audio_out, JSONL log |
| `config.py`, `cli.py` | config precedence; `talk`, `models`, `devices`, `doctor`, `install-command` |

Threads: a PortAudio input callback, a PortAudio output callback, the STT worker, the TTS worker, and the asyncio loop (frames are posted to it with `call_soon_threadsafe`).
