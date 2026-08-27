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
        "Live voice call is active. User speech is delivered as automatic speech "
        "transcription, and your response will be synthesized and played as audio. "
        "Respond in natural conversational language suitable for listening, with "
        "clear sentences and compact paragraphs. Avoid reading out raw URLs, dense "
        "markup, or unnecessary structural labels. Speech recognition can introduce "
        "homophones, misspelled names, missing punctuation, and incorrect technical "
        "terms. Silently correct an obvious error when the intended meaning is clear "
        "from context. If an ambiguity would materially change the requested action "
        "and you cannot infer the intended meaning reliably, ask one concise "
        "clarification question before acting. If the user explicitly asks for "
        "structured or visual output such as code, a table, chart, checklist, file, "
        "or exact formatting, provide the requested format instead of forcing it "
        "into conversational prose. When tool work is needed, accompany the first "
        "native tool call with one brief spoken acknowledgement so the user is not "
        "left in silence. On later tool turns, speak only for a key discovery, "
        "meaningful milestone, changed plan, or blocker; do not narrate routine tool "
        "use. End with a plain spoken response and no tool call. Do not mention "
        "transcription or audio-delivery mechanics unless relevant."
    )
