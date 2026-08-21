"""Public file and streaming transcription API backed only by Parakeet."""
from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np


def _read_pcm(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as stream:
        channels = stream.getnchannels()
        width = stream.getsampwidth()
        rate = stream.getframerate()
        raw = stream.readframes(stream.getnframes())
    if width == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise wave.Error(f"unsupported PCM sample width: {width}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32), rate


def transcribe_pcm(
    pcm: np.ndarray,
    sample_rate: int = 16000,
    config: dict[str, Any] | None = None,
) -> str:
    from usr.plugins.unified_voice.helpers.stt_providers import get_stt_provider
    return get_stt_provider(config).transcribe_pcm(pcm, sample_rate)


def transcribe(path: str, config: dict[str, Any] | None = None) -> str:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Audio file not found: {source}")
    from usr.plugins.unified_voice.helpers.stt_providers import get_stt_provider
    provider = get_stt_provider(config)
    if hasattr(provider, "transcribe_file"):
        return provider.transcribe_file(str(source))
    try:
        audio, rate = _read_pcm(source)
    except (wave.Error, EOFError):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as target:
            converted = Path(target.name)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(source), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(converted)],
                capture_output=True,
                check=True,
                timeout=60,
            )
            audio, rate = _read_pcm(converted)
        finally:
            converted.unlink(missing_ok=True)
    return provider.transcribe_pcm(audio, rate)


transcribe_file = transcribe


def prewarm(config: dict[str, Any] | None = None) -> None:
    from usr.plugins.unified_voice.helpers.stt_providers import get_stt_provider
    get_stt_provider(config).prewarm()


def supports_streaming(config: dict[str, Any] | None = None) -> bool:
    from usr.plugins.unified_voice.helpers.stt_providers import get_stt_provider
    return bool(getattr(get_stt_provider(config), "supports_streaming", False))


def create_stream(config: dict[str, Any] | None = None):
    from usr.plugins.unified_voice.helpers.stt_providers import get_stt_provider
    return get_stt_provider(config).create_stream()


def is_loaded() -> bool:
    from usr.plugins.unified_voice.helpers import stt_worker
    return stt_worker._singleton is not None
