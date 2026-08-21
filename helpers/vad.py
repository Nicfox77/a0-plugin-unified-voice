"""Small dependency-free energy VAD for the WebSocket call transport."""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
CHUNK_DURATION_MS = 40
VAD_MIN_SPEECH_MS = 250
VAD_SILENCE_MS = 700
STREAMING_EARLY_ENDPOINT_MS = 500


def update_start_evidence(current: int, is_speech: bool) -> int:
    """Accumulate speech onset while tolerating brief natural pauses."""
    return current + 1 if is_speech else max(0, current - 1)


class VoiceActivityDetector:
    def __init__(
        self,
        threshold: float = 0.015,
        neural_enabled: bool = True,
        neural_threshold: float = 0.5,
        neural_negative_threshold: float = 0.35,
    ):
        self.threshold = threshold
        self.neural_enabled = neural_enabled
        self.neural_threshold = neural_threshold
        self.neural_negative_threshold = min(neural_threshold, neural_negative_threshold)
        self.noise_floor = min(0.01, threshold * 0.5)
        self.history: list[bool] = []
        self.ever_had_speech = False
        self.neural_speech_active = False
        self.neural = None
        if neural_enabled:
            try:
                from usr.plugins.unified_voice.helpers.neural_vad import SileroVadStream
                self.neural = SileroVadStream()
            except Exception:
                self.neural = None

    def reset(self) -> None:
        self.history = []
        self.ever_had_speech = False
        self.neural_speech_active = False
        if self.neural is not None:
            self.neural.reset()

    def process_chunk(self, chunk: np.ndarray) -> dict:
        samples = chunk.astype(np.float32)
        if chunk.dtype == np.int16:
            samples /= 32768.0
        rms = float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0
        probability = self.neural.process(samples) if self.neural is not None else None
        if probability is not None:
            if probability >= self.neural_threshold:
                self.neural_speech_active = True
            elif probability < self.neural_negative_threshold:
                self.neural_speech_active = False
            speech = self.neural_speech_active
        else:
            # Energy fallback continuously follows steady noise, but adapts
            # much more slowly while speech is active to preserve separation.
            rate = 0.005 if self.ever_had_speech else 0.02
            if rms < max(self.threshold * 4.0, self.noise_floor * 4.0):
                self.noise_floor = (self.noise_floor * (1.0 - rate)) + (rms * rate)
            speech = rms > max(self.threshold, self.noise_floor * 3.0)
        self.history.append(speech)
        self.ever_had_speech = self.ever_had_speech or speech
        silence_chunks = max(1, VAD_SILENCE_MS // CHUNK_DURATION_MS)
        ended = self.ever_had_speech and len(self.history) >= silence_chunks and not any(self.history[-silence_chunks:])
        return {
            "is_speech": speech,
            "rms": rms,
            "speech_probability": probability,
            "has_ended": ended,
        }

    @property
    def speech_ratio(self) -> float:
        return sum(self.history) / len(self.history) if self.history else 0.0
