"""Policy for staged barge-in decisions."""
from __future__ import annotations

import re
from enum import Enum


class Decision(str, Enum):
    RESUME = "resume"
    INTERRUPT = "interrupt"
    WAIT = "wait"


BACKCHANNELS = {
    "mhm", "mm", "mmhm", "uh huh", "uhhuh", "yeah", "yep", "yes",
    "right", "okay", "ok", "got it", "sure", "i see",
}
FORCE_PHRASES = {
    "stop", "wait", "hold on", "no wait", "actually", "cancel",
    "never mind", "nevermind", "pause", "hang on",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", str(text or "").lower())).strip()


def classify(text: str, speech_ms: int, commit_ms: int = 850) -> Decision:
    normalized = normalize(text)
    if any(normalized == phrase or normalized.startswith(f"{phrase} ") for phrase in FORCE_PHRASES):
        return Decision.INTERRUPT
    if normalized in BACKCHANNELS:
        return Decision.RESUME
    words = normalized.split()
    # Duration is meaningful only after ASR confirms speech. Energy-only VAD
    # candidates frequently contain room noise or residual speaker echo.
    if not words:
        return Decision.RESUME
    if len(words) >= 2:
        return Decision.INTERRUPT
    if speech_ms >= commit_ms:
        return Decision.INTERRUPT
    return Decision.WAIT
