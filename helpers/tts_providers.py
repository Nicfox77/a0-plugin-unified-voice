"""TTS providers: local Pocket TTS and cloud Minimax."""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Callable, Generator, Iterable

import httpx

from . import runtime_config

# Type alias for PCM chunk tuples: (pcm_bytes, sample_rate, num_samples, elapsed)
PCM_CHUNK = tuple[bytes, int, int, float]


class PocketTTSBackend:
    """Local Pocket TTS backend (offline)."""
    provider_id = "pocket_tts"
    display_name = "Pocket TTS (Local)"

    def __init__(self, config: dict[str, Any], synthesize_fn, stream_fn):
        self.config = config
        self._synthesize_fn = synthesize_fn
        self._stream_fn = stream_fn

    def synthesize(self, text: str, voice: str | None = None) -> tuple[bytes, int]:
        return self._synthesize_fn(text, voice)

    def synthesize_stream(self, text: str, voice: str | None = None) -> Generator[PCM_CHUNK, None, None]:
        yield from self._stream_fn(text, voice)


class MinimaxTTSBackend:
    """Cloud Minimax TTS provider via T2A HTTP API."""
    provider_id = "minimax"
    display_name = "Minimax Cloud TTS"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = runtime_config.normalize_config(config) if config else {}
        self.api_key = (
            self.config.get("minimax_api_key")
            or
            os.environ.get("API_KEY_MINIMAX_CODING_PLAN")
            or os.environ.get("API_KEY_MINIMAX")
            or os.environ.get("MINIMAX_API_KEY")
            or ""
        )
        self.voice_id = self.config.get("tts_minimax_voice_id", "male-qn-qingse")
        self.model = self.config.get("tts_minimax_model", "speech-2.8-turbo")
        self.endpoint = self.config.get("tts_minimax_endpoint", "https://api-uw.minimax.io/v1/t2a_v2")
        self.emotion = self.config.get("tts_minimax_emotion", "")
        self.speed = float(self.config.get("tts_minimax_speed") or 1.0)
        self.pitch = int(float(self.config.get("tts_minimax_pitch") or 0))
        self.vol = float(self.config.get("tts_minimax_vol") or 1.0)
        # voice_modify parameters (separate from voice_setting)
        self.vm_intensity = self.config.get("tts_minimax_intensity", None)
        self.vm_timbre = self.config.get("tts_minimax_timbre", None)
        self.vm_pitch = self.config.get("tts_minimax_voicemodify_pitch", None)

    def _build_voice_setting(self, voice_id: str) -> dict:
        vs = {
            "voice_id": voice_id,
            "speed": self.speed,
            "vol": self.vol,
            "pitch": self.pitch,
        }
        if self.emotion:
            vs["emotion"] = self.emotion
        return vs

    def _build_voice_modify(self) -> dict | None:
        """Build voice_modify object if any params are set. Requires MP3 format."""
        vm = {}
        if self.vm_intensity not in (None, ""):
            vm["intensity"] = int(float(self.vm_intensity))
        if self.vm_timbre not in (None, ""):
            vm["timbre"] = int(float(self.vm_timbre))
        if self.vm_pitch not in (None, ""):
            vm["pitch"] = int(float(self.vm_pitch))
        return vm if vm else None

    def _normalize_text(self, text: str) -> str:
        """Apply text normalization (decimals, file extensions, IPs, etc.)."""
        try:
            from usr.plugins.unified_voice.helpers import text_processing
            return text_processing.prepare_text_for_tts(text, self.config)
        except Exception:
            return text

    def synthesize(self, text: str, voice: str | None = None) -> tuple[bytes, int]:
        """Synthesize text to PCM audio via Minimax T2A API."""
        if not self.api_key:
            raise RuntimeError("Minimax API key not found. Set API_KEY_MINIMAX or MINIMAX_API_KEY env var.")

        text = self._normalize_text(text)
        voice_id = voice or self.voice_id
        vm = self._build_voice_modify()

        # If voice_modify is set, we must use MP3 format (Minimax requirement).
        # Convert back to PCM via ffmpeg for the downstream pipeline.
        audio_format = "mp3" if vm else "pcm"

        resp = httpx.post(
            self.endpoint,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "text": text,
                "stream": False,
                "output_format": "hex",
                "language_boost": "auto",
                "voice_setting": self._build_voice_setting(voice_id),
                **({"voice_modify": vm} if vm else {}),
                "audio_setting": {
                    "sample_rate": 24000,
                    "bitrate": 256000,
                    "format": audio_format,
                    "channel": 1,
                },
            },
            timeout=45,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("base_resp", {}).get("status_code", 0) != 0:
            raise RuntimeError(f"Minimax TTS error: {data.get('base_resp', {}).get('status_msg', 'unknown')}")

        hex_audio = data.get("data", {}).get("audio", "")
        if not hex_audio:
            raise RuntimeError("Minimax TTS returned no audio data")
        raw_bytes = bytes.fromhex(hex_audio)

        if audio_format == "pcm":
            return raw_bytes, 24000

        # MP3 -> PCM via ffmpeg
        import tempfile, subprocess
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as mp3_in:
            mp3_in.write(raw_bytes)
            mp3_in.flush()
            pcm_out = mp3_in.name + ".pcm"
            subprocess.run(
                ["ffmpeg", "-y", "-i", mp3_in.name, "-f", "s16le", "-acodec", "pcm_s16le",
                 "-ar", "24000", "-ac", "1", pcm_out],
                capture_output=True, timeout=15,
            )
            with open(pcm_out, "rb") as f:
                pcm_bytes = f.read()
            os.unlink(pcm_out)

        return pcm_bytes, 24000

    def synthesize_stream(self, text: str, voice: str | None = None) -> Generator[PCM_CHUNK, None, None]:
        """Yield MiniMax PCM frames without repeating terminal full audio."""
        if not self.api_key:
            raise RuntimeError("Minimax API key not found. Set API_KEY_MINIMAX or MINIMAX_API_KEY env var.")
        text = self._normalize_text(text)
        voice_id = voice or self.voice_id
        vm = self._build_voice_modify()
        if vm:
            pcm, sample_rate = self.synthesize(text, voice=voice)
            if pcm:
                yield (pcm, sample_rate, len(pcm) // 2, 0.0)
            return

        payload = {
            "model": self.model,
            "text": text,
            "stream": True,
            "output_format": "hex",
            "language_boost": "auto",
            "voice_setting": self._build_voice_setting(voice_id),
            "audio_setting": {
                "sample_rate": 24000,
                "bitrate": 256000,
                "format": "pcm",
                "channel": 1,
            },
        }
        emitted = bytearray()
        with httpx.stream(
            "POST",
            self.endpoint,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=45,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not str(line).startswith("data:"):
                    continue
                data = json.loads(str(line)[5:])
                base = data.get("base_resp") or {}
                if base.get("status_code", 0) != 0:
                    raise RuntimeError(f"Minimax TTS error: {base.get('status_msg', 'unknown')}")
                item = data.get("data") or {}
                raw = bytes.fromhex(item.get("audio") or "")
                if not raw:
                    continue
                if item.get("status") == 2 and emitted and raw.startswith(emitted):
                    raw = raw[len(emitted):]
                if raw:
                    emitted.extend(raw)
                    yield (raw, 24000, len(raw) // 2, 0.0)


class RemotePocketTTSBackend:
    """Remote Pocket TTS via HTTP server (self-hosted on GPU/CPU machine)."""
    provider_id = "remote_pockettts"
    display_name = "Pocket TTS (Remote)"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = runtime_config.normalize_config(config) if config else {}
        self.endpoint = self.config.get("tts_endpoint", "http://127.0.0.1:8001")

    def synthesize(self, text: str, voice: str | None = None) -> tuple[bytes, int]:
        import base64
        if not (text or "").strip():
            return b"", 24000
        resp = httpx.post(
            f"{self.endpoint}/v1/tts",
            headers={"Content-Type": "application/json"},
            json={"text": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        audio_b64 = data.get("audio_b64", "")
        if not audio_b64:
            raise RuntimeError("Remote PocketTTS returned no audio")
        pcm_bytes = base64.b64decode(audio_b64)
        return pcm_bytes, data.get("sample_rate", 24000)

    def synthesize_stream(self, text: str, voice: str | None = None) -> Generator[PCM_CHUNK, None, None]:
        pcm, sample_rate = self.synthesize(text, voice=voice)
        if pcm:
            yield (pcm, sample_rate, len(pcm) // 2, 0.0)


PROVIDERS = {
    "pocket_tts": PocketTTSBackend,
    "minimax": MinimaxTTSBackend,
    "remote_pockettts": RemotePocketTTSBackend,
}


def get_tts_backend(
    config: dict[str, Any] | None,
    pocket_synthesize: Callable[[str, str | None], tuple[bytes, int]] | None = None,
    pocket_stream: Callable[[str, str | None], Iterable[PCM_CHUNK]] | None = None,
):
    """Get the configured TTS backend. Falls back to pocket_tts if not set."""
    cfg = runtime_config.get_config() if config is None else runtime_config.normalize_config(config)
    provider_id = cfg.get("tts_provider", "pocket_tts")

    if provider_id == "minimax":
        return MinimaxTTSBackend(cfg)

    if provider_id == "remote_pockettts":
        return RemotePocketTTSBackend(cfg)

    if provider_id == "pocket_tts":
        if pocket_synthesize is None or pocket_stream is None:
            raise ValueError("pocket_synthesize and pocket_stream are required for pocket_tts backend")
        return PocketTTSBackend(cfg, pocket_synthesize, pocket_stream)

    # Default fallback
    if pocket_synthesize is None or pocket_stream is None:
        raise ValueError(f"Unknown TTS provider '{provider_id}' and no pocket_synthesize/pocket_stream provided")
    return PocketTTSBackend(cfg, pocket_synthesize, pocket_stream)


def provider_label(provider_id: str = "pocket_tts") -> str:
    provider = PROVIDERS.get(provider_id)
    return provider.display_name if provider else provider_id


async def synthesize_async(backend, text: str, voice: str | None = None) -> tuple[bytes, int]:
    return await asyncio.to_thread(backend.synthesize, text, voice)
