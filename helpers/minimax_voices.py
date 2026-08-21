"""MiniMax reusable cloned/designed voice management."""
from __future__ import annotations

import base64
import os
import re
from typing import Any

import httpx

from usr.plugins.unified_voice.helpers import runtime_config

API_BASE = "https://api.minimax.io"


def _config() -> dict[str, Any]:
    return runtime_config.get_config(include_secrets=True)


def _key() -> str:
    cfg = _config()
    key = (os.environ.get("API_KEY_MINIMAX") or os.environ.get("MINIMAX_API_KEY")
           or os.environ.get("API_KEY_MINIMAX_CODING_PLAN") or cfg.get("minimax_api_key") or "")
    if not key:
        raise RuntimeError("MiniMax API key not found")
    return str(key)


def _client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE, headers={"Authorization": f"Bearer {_key()}"}, timeout=120)


def _check(data: dict[str, Any]) -> dict[str, Any]:
    status = data.get("base_resp", {}).get("status_code", 0)
    if status:
        raise RuntimeError(data.get("base_resp", {}).get("status_msg") or f"MiniMax error {status}")
    return data


def _save_default(voice_id: str) -> None:
    from helpers import plugins
    current = plugins.get_plugin_config("unified_voice") or {}
    current["tts_minimax_voice_id"] = voice_id
    plugins.save_plugin_config("unified_voice", "", "", current)


def _activate(client: httpx.Client, voice_id: str) -> None:
    """First TTS use makes a newly created voice persistent and queryable."""
    response = client.post("/v1/t2a_v2", json={
        "model": "speech-2.8-turbo", "text": "Voice successfully created.", "stream": False,
        "output_format": "hex", "voice_setting": {"voice_id": voice_id, "speed": 1, "vol": 1, "pitch": 0},
        "audio_setting": {"sample_rate": 24000, "bitrate": 128000, "format": "pcm", "channel": 1},
    })
    response.raise_for_status()
    _check(response.json())


def list_voices() -> dict[str, Any]:
    with _client() as client:
        data = _check(client.post("/v1/get_voice", json={"voice_type": "all"}).json())
    voices = []
    for voice_type, source in (("system", "system_voice"), ("voice_cloning", "voice_cloning"),
                               ("voice_generation", "voice_generation")):
        for voice in data.get(source, []) or []:
            voices.append({**voice, "voice_type": voice_type})
    return {"ok": True, "voices": voices, "active_voice": _config().get("tts_minimax_voice_id", "")}


def clone_upload(name: str, audio_base64: str, filename: str = "voice.wav", set_default: bool = True) -> dict[str, Any]:
    voice_id = name.strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{6,254}[A-Za-z0-9]", voice_id):
        raise ValueError("Voice ID must be 8-256 characters, start with a letter, and contain only letters, digits, - or _")
    raw = base64.b64decode(audio_base64.split(",", 1)[-1], validate=True)
    if len(raw) > 20 * 1024 * 1024:
        raise ValueError("Clone audio must be 20 MB or smaller")
    suffix = os.path.splitext(filename)[1].lower() or ".wav"
    if suffix not in {".wav", ".mp3", ".m4a"}:
        raise ValueError("Clone audio must be WAV, MP3, or M4A")
    with _client() as client:
        upload = client.post("/v1/files/upload", data={"purpose": "voice_clone"},
                             files={"file": (filename, raw, "application/octet-stream")})
        upload.raise_for_status()
        file_id = _check(upload.json())["file"]["file_id"]
        response = client.post("/v1/voice_clone", json={"file_id": file_id, "voice_id": voice_id})
        response.raise_for_status()
        _check(response.json())
        _activate(client, voice_id)
    if set_default:
        _save_default(voice_id)
    return {"ok": True, "voice_id": voice_id, "active_voice": voice_id if set_default else _config().get("tts_minimax_voice_id", "")}


def design(prompt: str, preview_text: str, voice_id: str = "", set_default: bool = True) -> dict[str, Any]:
    payload = {"prompt": prompt.strip(), "preview_text": preview_text.strip()}
    if not payload["prompt"] or not payload["preview_text"]:
        raise ValueError("Voice description and preview text are required")
    if voice_id.strip():
        payload["voice_id"] = voice_id.strip()
    with _client() as client:
        response = client.post("/v1/voice_design", json=payload)
        response.raise_for_status()
        data = _check(response.json())
    created_id = data["voice_id"]
    with _client() as client:
        _activate(client, created_id)
    if set_default:
        _save_default(created_id)
    return {"ok": True, "voice_id": created_id, "trial_audio": data.get("trial_audio", ""),
            "active_voice": created_id if set_default else _config().get("tts_minimax_voice_id", "")}


def set_default(voice_id: str) -> dict[str, Any]:
    if not voice_id.strip():
        raise ValueError("Voice ID is required")
    _save_default(voice_id.strip())
    return {"ok": True, "active_voice": voice_id.strip()}
