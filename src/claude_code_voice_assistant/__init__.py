"""claude-code-voice-assistant: a hands-free, two-way spoken assistant for Claude Code.

Not Claude Code's built-in /voice dictation: this package runs a full spoken
conversation (local STT/TTS/VAD via sherpa-onnx, Claude Agent SDK brain,
barge-in with acoustic echo cancellation).
"""

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("claude-code-voice-assistant")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.1.2"
