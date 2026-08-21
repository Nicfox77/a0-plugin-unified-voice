"""Minimal real-time call transport configuration."""
from __future__ import annotations

from typing import Any

PLUGIN_NAME = "unified_voice"
DEFAULT_CONFIG = {"tts": {"send_pacing_ms": 0, "ws_frame_ms": 80}}


def _integer(value: Any, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def normalize_config(config: dict[str, Any] | None) -> dict[str, Any]:
    source = config if isinstance(config, dict) else {}
    source_tts = source.get("tts") if isinstance(source.get("tts"), dict) else {}
    return {
        "tts": {
            "send_pacing_ms": _integer(source_tts.get("send_pacing_ms"), 0, 0, 100),
            "ws_frame_ms": _integer(source_tts.get("ws_frame_ms"), 80, 20, 250),
        }
    }


def get_config() -> dict[str, Any]:
    try:
        from helpers import plugins
        return normalize_config(plugins.get_plugin_config(PLUGIN_NAME) or {})
    except Exception:
        return normalize_config({})


def format_transcript_for_agent(transcript: str, config: dict[str, Any] | None = None) -> str:
    del config
    return str(transcript or "").strip()


def get_voice_extras_message(config: dict[str, Any] | None = None) -> str:
    del config
    return (
        "Live voice call: the current user input was transcribed from speech. "
        "Reply naturally for speech synthesis; keep visual formatting and raw URLs to a minimum."
    )
