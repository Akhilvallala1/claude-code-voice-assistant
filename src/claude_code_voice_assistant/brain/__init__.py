from __future__ import annotations

from .base import Brain, BrainEvent, BrainOptions, TextDelta, ToolUse, TurnDone
from .cli import CliBrain, StreamJsonParser
from .fake import FakeBrain, FakeReply
from .sdk import SdkBrain

__all__ = ["Brain", "BrainEvent", "BrainOptions", "CliBrain", "FakeBrain", "FakeReply", "SdkBrain",
           "StreamJsonParser", "TextDelta", "ToolUse", "TurnDone", "make_brain"]


def make_brain(kind: str, opts: BrainOptions) -> Brain:
    if kind == "sdk":
        return SdkBrain(opts)
    if kind == "cli":
        return CliBrain(opts)
    if kind == "fake":
        return FakeBrain()
    raise ValueError(f"unknown brain {kind!r} (expected sdk, cli or fake)")
