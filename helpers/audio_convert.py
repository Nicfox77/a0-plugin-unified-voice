"""
Audio conversion utilities for the unified_voice plugin.

Handles PCM/WAV/OGG conversions needed for:
  - Telegram voice messages (OGG/Opus)
  - Parakeet STT input (16kHz mono WAV)
  - PCM chunk concatenation with silence gaps
"""
from __future__ import annotations

import os
import subprocess
import struct
import wave
from pathlib import Path


def pcm_to_wav_file(pcm_bytes: bytes, sample_rate: int, wav_path: str) -> bool:
    """Write raw int16 PCM bytes as a proper WAV file."""
    try:
        with wave.open(wav_path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)  # int16 = 2 bytes
            wav.setframerate(sample_rate)
            wav.writeframes(pcm_bytes)
        return os.path.isfile(wav_path) and os.path.getsize(wav_path) > 44
    except Exception:
        return False


def wav_to_pcm(wav_path: str) -> tuple[bytes, int]:
    """Read a WAV file and return (pcm_int16_bytes, sample_rate)."""
    with wave.open(wav_path, "rb") as wav:
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    return frames, sample_rate


def concatenate_pcm(pcm_chunks: list[bytes], silence_ms: int = 200, sample_rate: int = 24000) -> bytes:
    """Concatenate PCM int16 chunks with silence gaps between them.

    Args:
        pcm_chunks: List of raw int16 PCM byte strings.
        silence_ms: Milliseconds of silence to insert between chunks.
        sample_rate: Sample rate of the PCM data.

    Returns:
        Combined PCM bytes.
    """
    if not pcm_chunks:
        return b""

    # Calculate silence bytes: 2 bytes per sample (int16) * sample_rate * duration
    silence_samples = int(sample_rate * (silence_ms / 1000.0))
    silence = b"\x00\x00" * silence_samples

    parts = []
    for i, chunk in enumerate(pcm_chunks):
        if chunk:
            parts.append(chunk)
            if i < len(pcm_chunks) - 1 and silence_ms > 0:
                parts.append(silence)

    return b"".join(parts)


def convert_wav_to_ogg_opus(wav_path: str, ogg_path: str) -> bool:
    """Convert WAV to Telegram voice-compatible OGG/Opus. Returns True on success."""
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", wav_path,
                "-vn", "-c:a", "libopus", "-b:a", "48k",
                "-ar", "48000", "-ac", "1",
                ogg_path,
            ],
            capture_output=True, timeout=60, check=True,
        )
        return os.path.isfile(ogg_path) and os.path.getsize(ogg_path) > 0
    except Exception:
        return False


def convert_wav_to_mp3(wav_path: str, mp3_path: str) -> bool:
    """Convert WAV to MP3 using ffmpeg. Returns True on success."""
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", wav_path,
                "-codec:a", "libmp3lame", "-qscale:a", "2",
                mp3_path,
            ],
            capture_output=True, timeout=60, check=True,
        )
        return os.path.isfile(mp3_path) and os.path.getsize(mp3_path) > 0
    except Exception:
        return False


def convert_wav_to_voice(wav_path: str, output_dir: str, base_name: str) -> str | None:
    """Convert WAV to Telegram voice format (OGG/Opus), with MP3/WAV fallback.

    Returns the path to the output file, or None if all conversions failed.
    """
    ogg_path = os.path.join(output_dir, base_name + ".ogg")
    if convert_wav_to_ogg_opus(wav_path, ogg_path):
        return ogg_path

    mp3_path = os.path.join(output_dir, base_name + ".mp3")
    if convert_wav_to_mp3(wav_path, mp3_path):
        return mp3_path

    # Last resort: return the WAV itself
    if os.path.isfile(wav_path) and os.path.getsize(wav_path) > 0:
        return wav_path

    return None


def convert_to_wav_16k_mono(input_path: str, output_path: str | None = None) -> str | None:
    """Convert any audio file to 16kHz mono WAV using ffmpeg.

    Args:
        input_path: Path to the input audio file (OGG, MP3, WAV, etc.)
        output_path: Optional output path. If None, generates a temp path.

    Returns:
        Path to the WAV file, or None if conversion failed.
    """
    if output_path is None:
        import tempfile
        fd, output_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", input_path,
                "-ar", "16000", "-ac", "1",
                "-c:a", "pcm_s16le",
                output_path,
            ],
            capture_output=True, timeout=60, check=False,
        )
        if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
            return output_path
    except Exception:
        pass
    return None


def convert_audio_to_wav(input_path: str, output_path: str | None = None,
                         sample_rate: int = 16000, mono: bool = True) -> str | None:
    """Convert any audio file to WAV with specified parameters.

    Args:
        input_path: Path to the input audio file.
        output_path: Optional output path.
        sample_rate: Target sample rate (default 16000).
        mono: Whether to convert to mono.

    Returns:
        Path to the WAV file, or None if conversion failed.
    """
    if output_path is None:
        import tempfile
        fd, output_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
    ]
    if mono:
        cmd.extend(["-ac", "1"])
    cmd.append(output_path)

    try:
        subprocess.run(cmd, capture_output=True, timeout=60, check=False)
        if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
            return output_path
    except Exception:
        pass
    return None
