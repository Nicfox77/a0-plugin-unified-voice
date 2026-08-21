"""STT providers: local/remote Parakeet and cloud Soniox/xAI."""
from __future__ import annotations

import re
import os
import json
import time
import asyncio
import threading
from typing import Any

import numpy as np

from usr.plugins.unified_voice.helpers import runtime_config
from usr.plugins.unified_voice.helpers import dictionary


def clean_transcript(text: str) -> str:
    text = re.sub(r"\s*<[-A-Za-z]{2,12}>\s*", " ", str(text or ""))
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    if not re.search(r'[.!?]["\'\u201d\u2019\)\]]*$', text):
        text = re.sub(r"[,;:]+$", "", text).rstrip() + "."
    return text


def _resample(audio: np.ndarray, source_rate: int, target_rate: int = 16000) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if source_rate == target_rate or not len(audio):
        return np.ascontiguousarray(audio)
    target_len = max(1, int(round(len(audio) * target_rate / source_rate)))
    return np.interp(
        np.linspace(0, len(audio) - 1, target_len),
        np.arange(len(audio)),
        audio,
    ).astype(np.float32)


class ParakeetSTTProvider:
    provider_id = "parakeet"
    display_name = "Parakeet Unified EN (offline streaming)"
    supports_streaming = True

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = runtime_config.normalize_config(config)

    def prewarm(self) -> None:
        from usr.plugins.unified_voice.helpers.stt_worker import get_worker
        get_worker(self.config)

    def create_stream(self):
        from usr.plugins.unified_voice.helpers.stt_worker import get_worker
        return get_worker(self.config).create_stream()

    def transcribe_pcm(self, pcm: np.ndarray, sample_rate: int = 16000) -> str:
        audio = _resample(pcm, sample_rate)
        stream = self.create_stream()
        try:
            for position in range(0, len(audio), 1600):
                stream.feed(audio[position : position + 1600])
            return clean_transcript(stream.finalize())
        except Exception:
            stream.close()
            raise

    def transcribe(self, audio: np.ndarray) -> str:
        return self.transcribe_pcm(audio, 16000)


class RemoteParakeetSTTProvider:
    provider_id = "remote_parakeet"
    display_name = "Parakeet Unified EN (remote Vulkan streaming)"
    supports_streaming = True

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = runtime_config.normalize_config(config)
        self.endpoint = str(self.config.get("stt_endpoint") or "").rstrip("/")
        if not self.endpoint:
            raise RuntimeError("Remote Parakeet endpoint is not configured")

    @property
    def websocket_url(self) -> str:
        if self.endpoint.startswith("https://"):
            base = "wss://" + self.endpoint.removeprefix("https://")
        elif self.endpoint.startswith("http://"):
            base = "ws://" + self.endpoint.removeprefix("http://")
        else:
            raise RuntimeError("Remote Parakeet endpoint must use http:// or https://")
        return f"{base}/v1/audio/transcriptions/stream"

    def prewarm(self) -> None:
        import httpx

        timeout = float(self.config.get("stt_request_timeout_s") or 120)
        response = httpx.get(f"{self.endpoint}/health", timeout=min(timeout, 30.0))
        response.raise_for_status()
        health = response.json()
        if not health.get("ready"):
            raise RuntimeError(f"Remote Parakeet is not ready: {health}")

    def create_stream(self):
        return RemoteParakeetStream(self)

    def transcribe_pcm(self, pcm: np.ndarray, sample_rate: int = 16000) -> str:
        import base64
        import httpx

        audio = _resample(pcm, sample_rate)
        raw = np.clip(audio * 32768.0, -32768, 32767).astype("<i2").tobytes()
        timeout = float(self.config.get("stt_request_timeout_s") or 120)
        response = httpx.post(
            f"{self.endpoint}/v1/audio/transcriptions/pcm",
            json={
                "audio_b64": base64.b64encode(raw).decode("ascii"),
                "sample_rate": 16000,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return clean_transcript(response.json().get("text", ""))

    def transcribe(self, audio: np.ndarray) -> str:
        return self.transcribe_pcm(audio, 16000)


class RemoteParakeetStream:
    """Synchronous adapter for the remote service's streaming WebSocket."""

    def __init__(self, provider: RemoteParakeetSTTProvider):
        from websockets.sync.client import connect

        self.provider = provider
        self.ws = connect(provider.websocket_url, open_timeout=15, close_timeout=5)
        # ``websockets.sync`` permits only one active recv/recv_streaming call.
        # Endpointing runs independently from the browser receive loop, so the
        # final audio feed can overlap finalize unless the whole request/reply
        # exchange is serialized here.
        self._io_lock = threading.RLock()
        self.closed = False
        self.last_text = ""
        ready = self._receive()
        if ready.get("type") != "ready":
            self.close()
            raise RuntimeError(f"Remote Parakeet stream did not become ready: {ready}")

    def _receive(self) -> dict[str, Any]:
        message = json.loads(self.ws.recv())
        if message.get("type") == "error":
            raise RuntimeError(str(message.get("error") or "Remote Parakeet error"))
        return message

    def feed(self, pcm: np.ndarray) -> str:
        with self._io_lock:
            if self.closed:
                return self.last_text
            audio = np.clip(np.asarray(pcm, dtype=np.float32), -1, 1)
            if not audio.size:
                return self.last_text
            self.ws.send((audio * 32767).astype("<i2").tobytes())
            update = self._receive()
            if update.get("type") != "partial":
                raise RuntimeError(f"Unexpected Remote Parakeet frame: {update}")
            self.last_text = str(update.get("text") or self.last_text)
            return self.last_text

    def endpoint_reached(self) -> bool:
        return False

    def finalize(self) -> str:
        with self._io_lock:
            if self.closed:
                return clean_transcript(self.last_text)
            try:
                self.ws.send(json.dumps({"type": "finish"}))
                result = self._receive()
                if result.get("type") != "final":
                    raise RuntimeError(f"Unexpected Remote Parakeet frame: {result}")
                self.last_text = str(result.get("text") or self.last_text)
                return clean_transcript(self.last_text)
            finally:
                self.close()

    def close(self) -> None:
        with self._io_lock:
            if self.closed:
                return
            self.closed = True
            try:
                self.ws.close()
            except Exception:
                pass


class SonioxSTTProvider:
    """Cloud Soniox STT provider via WebSocket API."""
    provider_id = "soniox"
    display_name = "Soniox Cloud STT (streaming)"
    supports_streaming = True
    realtime_url = "wss://stt-rt.soniox.com/transcribe-websocket"
    api_base_url = "https://api.soniox.com"

    # Static domain context biasing Soniox toward our conversational domain.
    _GENERAL_CONTEXT: list[dict[str, str]] = [
        {"key": "domain", "value": "Software development and infrastructure"},
        {"key": "topic", "value": "AI assistant conversation about software engineering, DevOps, and startup work"},
    ]

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = runtime_config.normalize_config(config)
        self.api_key = os.environ.get("SONIOX_API_KEY", "")

    def _get_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        # Fallback: check config
        key = self.config.get("soniox_api_key", "")
        if key:
            return key
        raise RuntimeError("Soniox API key not found. Set SONIOX_API_KEY env var or soniox_api_key in config.")

    def _language_hints(self) -> list[str]:
        language = str(self.config.get("stt_language") or "auto").strip().lower()
        return [] if language in {"", "auto"} else [language]

    def _soniox_context(self) -> dict[str, Any] | None:
        """Build a Soniox ``context`` object from the custom dictionary.

        Returns ``None`` when there are no custom terms so we never send an
        empty/degenerate context payload. Canonical terms are extracted from
        the dictionary's ``canonical = alias, alias`` syntax so Soniox receives
        clean vocabulary words rather than alias rewrite rules.

        See https://soniox.com/docs/stt/concepts/context for the context spec.
        """
        raw_terms = dictionary.read_terms()
        terms: list[str] = []
        seen: set[str] = set()
        for line in raw_terms:
            canonical = re.split(r"\s*=>|\s*=\s*", line, maxsplit=1)[0].strip()
            if not canonical:
                continue
            key = canonical.casefold()
            if key in seen:
                continue
            seen.add(key)
            terms.append(canonical)
        if not terms:
            return None
        return {"terms": terms, "general": list(self._GENERAL_CONTEXT)}

    def prewarm(self) -> None:
        self._get_api_key()

    def create_stream(self):
        return SonioxRealtimeStream(self)

    def transcribe_pcm(self, pcm: np.ndarray, sample_rate: int = 16000) -> str:
        stream = self.create_stream()
        try:
            stream.feed(_resample(pcm, sample_rate, 16000))
            return stream.finalize()
        except Exception:
            stream.close()
            raise

    def transcribe_file(self, path: str) -> str:
        """Use Soniox's asynchronous file API for completed recordings."""
        import httpx
        api_key = self._get_api_key()
        headers = {"Authorization": f"Bearer {api_key}"}
        timeout = float(self.config.get("stt_request_timeout_s") or 120)
        file_id = transcription_id = None
        with httpx.Client(base_url=self.api_base_url, headers=headers, timeout=timeout) as client:
            try:
                with open(path, "rb") as audio:
                    response = client.post("/v1/files", files={"file": (os.path.basename(path), audio)})
                response.raise_for_status()
                file_id = response.json()["id"]
                payload: dict[str, Any] = {"model": "stt-async-v4", "file_id": file_id}
                hints = self._language_hints()
                if hints:
                    payload["language_hints"] = hints
                context = self._soniox_context()
                if context:
                    payload["context"] = context
                response = client.post("/v1/transcriptions", json=payload)
                response.raise_for_status()
                transcription_id = response.json()["id"]
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    response = client.get(f"/v1/transcriptions/{transcription_id}")
                    response.raise_for_status()
                    status = response.json()
                    if status.get("status") == "completed":
                        break
                    if status.get("status") == "error":
                        raise RuntimeError(status.get("error_message") or "Soniox transcription failed")
                    time.sleep(0.5)
                else:
                    raise TimeoutError("Soniox async transcription timed out")
                response = client.get(f"/v1/transcriptions/{transcription_id}/transcript")
                response.raise_for_status()
                tokens = response.json().get("tokens", [])
                return clean_transcript("".join(t.get("text", "") for t in tokens))
            finally:
                if transcription_id:
                    try: client.delete(f"/v1/transcriptions/{transcription_id}")
                    except Exception: pass
                if file_id:
                    try: client.delete(f"/v1/files/{file_id}")
                    except Exception: pass

    def transcribe(self, audio: np.ndarray) -> str:
        return self.transcribe_pcm(audio, 16000)


class SonioxRealtimeStream:
    """Synchronous adapter matching the voice gateway's streaming contract."""
    def __init__(self, provider: SonioxSTTProvider):
        from websockets.sync.client import connect
        self.provider = provider
        self.ws = connect(provider.realtime_url, open_timeout=15, close_timeout=5)
        self.final_tokens: list[str] = []
        self.error: Exception | None = None
        self.finished = threading.Event()
        config: dict[str, Any] = {
            "api_key": provider._get_api_key(), "model": "stt-rt-v5",
            "audio_format": "pcm_s16le", "sample_rate": 16000, "num_channels": 1,
            "enable_endpoint_detection": True,
        }
        hints = provider._language_hints()
        if hints:
            config["language_hints"] = hints
        context = provider._soniox_context()
        if context:
            config["context"] = context
        self.ws.send(json.dumps(config))
        self.receiver = threading.Thread(target=self._receive, daemon=True)
        self.receiver.start()

    def _receive(self) -> None:
        try:
            while True:
                data = json.loads(self.ws.recv())
                if data.get("error_code") is not None:
                    raise RuntimeError(f"{data.get('error_code')}: {data.get('error_message', 'Soniox error')}")
                self.final_tokens.extend(
                    token.get("text", "") for token in data.get("tokens", []) if token.get("is_final")
                )
                if data.get("finished"):
                    return
        except Exception as exc:
            if not self.finished.is_set():
                self.error = exc
        finally:
            self.finished.set()

    def feed(self, pcm: np.ndarray) -> None:
        audio = np.clip(np.asarray(pcm, dtype=np.float32), -1, 1)
        if audio.size:
            self.ws.send((audio * 32767).astype("<i2").tobytes())

    def endpoint_reached(self) -> bool:
        return False  # Gateway energy VAD owns turn endpointing.

    def finalize(self) -> str:
        self.ws.send("")
        timeout = float(self.provider.config.get("stt_request_timeout_s") or 120)
        if not self.finished.wait(timeout):
            self.close()
            raise TimeoutError("Soniox real-time finalization timed out")
        if self.error:
            raise self.error
        self.close()
        return clean_transcript("".join(self.final_tokens))

    def close(self) -> None:
        try: self.ws.close()
        except Exception: pass


class XAISTTProvider:
    """Cloud xAI Grok STT provider via REST API."""
    provider_id = "xai"
    display_name = "xAI Grok Cloud STT"
    supports_streaming = False

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = runtime_config.normalize_config(config)

    def _get_api_key(self) -> str:
        key = os.environ.get("API_KEY_XAI", "")
        if key:
            return key
        raise RuntimeError("xAI API key not found. Set API_KEY_XAI env var.")

    def transcribe_pcm(self, pcm: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe PCM via xAI Grok STT REST API."""
        import tempfile
        import subprocess
        import httpx

        audio = _resample(pcm, sample_rate, 16000)
        api_key = self._get_api_key()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            import wave
            wav_path = f.name
            with wave.open(wav_path, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes((audio * 32768).astype("<i2").tobytes())

        try:
            with open(wav_path, "rb") as audio_file:
                resp = httpx.post(
                    "https://api.x.ai/v1/stt",
                    headers={"Authorization": f"Bearer {api_key}"},
                    files={"file": ("audio.wav", audio_file, "audio/wav")},
                    data={"model": "grok-transcribe"},
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
                return clean_transcript(data.get("text", ""))
        finally:
            import os as _os
            _os.unlink(wav_path)

    def transcribe(self, audio: np.ndarray) -> str:
        return self.transcribe_pcm(audio, 16000)


PROVIDERS = {
    "parakeet": ParakeetSTTProvider,
    "remote_parakeet": RemoteParakeetSTTProvider,
    "soniox": SonioxSTTProvider,
    "xai": XAISTTProvider,
}


def get_stt_provider(config: dict[str, Any] | None = None):
    """Get the configured STT provider. Falls back to parakeet if not set."""
    cfg = runtime_config.normalize_config(config) if config else runtime_config.get_config()
    provider_id = cfg.get("stt_provider", "parakeet")

    if provider_id not in PROVIDERS:
        provider_id = "parakeet"

    if provider_id == "parakeet":
        from usr.plugins.unified_voice.helpers import model_assets
        model_assets.ensure_provider_assets(cfg)
        return ParakeetSTTProvider(cfg)

    return PROVIDERS[provider_id](cfg)


def provider_label(provider_id: str = "parakeet") -> str:
    provider = PROVIDERS.get(provider_id)
    return provider.display_name if provider else provider_id
