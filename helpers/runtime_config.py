"""Configuration for the offline-only Parakeet and Pocket TTS stack."""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from usr.plugins.unified_voice.helpers.paths import (
    DICTIONARY_FILE,
    LEGACY_VOICES_DIR,
    PARAKEET_GGUF_PATH,
    SPEAKERS_DIR,
    VOICES_DIR,
)

PLUGIN_NAME = "unified_voice"

DEFAULT_CONFIG: dict[str, Any] = {
    "tts_enabled": True,
    "tts_provider": "pocket_tts",
    "tts_endpoint": "http://127.0.0.1:8001",
    "tts_minimax_voice_id": "male-qn-qingse",
    "tts_minimax_model": "speech-2.8-hd",
    "tts_minimax_endpoint": "https://api-uw.minimax.io/v1/t2a_v2",
    "tts_minimax_emotion": "",
    "tts_minimax_speed": 1.0,
    "tts_minimax_pitch": 0,
    "tts_minimax_vol": 1.0,
    "tts_minimax_intensity": None,    # voice_modify: -100 (stronger) to 100 (softer)
    "tts_minimax_timbre": None,       # voice_modify: -100 (fuller) to 100 (crisper)
    "tts_minimax_voicemodify_pitch": None,  # voice_modify: -100 (deeper) to 100 (brighter)
    "minimax_api_key": "",
    "tts_voice_path": "",
    "tts_quantize": True,
    "tts_temp": 0.8,
    "tts_eos_threshold": -4.0,
    "tts_lsd_decode_steps": 1,
    "tts_frames_after_eos": 8,
    "tts_request_timeout_s": 120.0,
    "tts_chunk_mode": "paragraph",
    "tts_first_chunk_chars": 220,
    "tts_max_chunk_chars": 700,
    "tts_inter_chunk_pause_ms": 200,
    "tts_normalize_text": True,
    "tts_strip_markdown": True,
    "stt_enabled": True,
    "stt_provider": "parakeet",
    "stt_endpoint": "",
    "soniox_api_key": "",
    "stt_threads": "auto",
    "stt_language": "en",
    "stt_model_path": str(PARAKEET_GGUF_PATH),
    "stt_worker_binary": "",
    "stt_request_timeout_s": 120.0,
    "stt_hotwords_file": str(DICTIONARY_FILE),
    "stt_hotwords_score": 1.5,
    "endpoint_extend_grace_ms": 350,
    "vad_silence_timeout_ms": 700,
    "vad_min_speech_ms": 300,
    "vad_preroll_ms": 1500,
    "vad_energy_threshold": 0.015,
    "vad_neural_enabled": True,
    "vad_speech_probability": 0.5,
    "vad_negative_probability": 0.35,
    "smart_turn_enabled": True,
    "smart_turn_threshold": 0.5,
    "smart_turn_prewarm": True,
    "barge_in_duck_gain": 0.18,
    "barge_in_commit_ms": 850,
    "barge_in_short_silence_ms": 320,
    "speaker_matching_enabled": False,
    "speaker_active_profile": "",
    "speaker_threshold": 0.65,
    "speaker_min_seconds": 0.9,
    "speaker_profiles_dir": str(SPEAKERS_DIR),
}


def _int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        return min(maximum, max(minimum, int(float(value))))
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        return min(maximum, max(minimum, float(value)))
    except (TypeError, ValueError):
        return default


def _threads(value: Any) -> int:
    if isinstance(value, str) and value.strip().lower() in {"", "auto", "0"}:
        value = 0
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        parsed = 0
    return parsed if parsed > 0 else max(1, min(8, os.cpu_count() or 1))


def normalize_config(config: dict[str, Any] | None) -> dict[str, Any]:
    # Only copy supported keys. This deliberately drops legacy cloud,
    # Zipformer, Soniox, punctuation, and alternate-STT settings.
    source = config or {}
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg.update({key: value for key, value in source.items() if key in DEFAULT_CONFIG})
    cfg["tts_enabled"] = bool(cfg["tts_enabled"])
    cfg["tts_provider"] = str(cfg["tts_provider"] or "pocket_tts")
    cfg["tts_endpoint"] = str(cfg["tts_endpoint"] or "http://127.0.0.1:8001").strip().rstrip("/")
    cfg["tts_minimax_voice_id"] = str(cfg["tts_minimax_voice_id"] or "male-qn-qingse").strip()
    cfg["tts_minimax_model"] = str(cfg["tts_minimax_model"] or "speech-2.8-turbo").strip()
    cfg["tts_minimax_endpoint"] = str(cfg["tts_minimax_endpoint"] or "https://api-uw.minimax.io/v1/t2a_v2").strip()
    cfg["minimax_api_key"] = str(cfg["minimax_api_key"] or "").strip()
    cfg["tts_voice_path"] = str(cfg.get("tts_voice_path") or "").strip()
    if cfg["tts_voice_path"]:
        try:
            old = Path(cfg["tts_voice_path"]).expanduser().resolve()
            rel = old.relative_to(LEGACY_VOICES_DIR.resolve())
            migrated = VOICES_DIR / rel
            if migrated.exists():
                cfg["tts_voice_path"] = str(migrated)
        except (OSError, ValueError):
            pass
    cfg["tts_quantize"] = bool(cfg["tts_quantize"])
    cfg["tts_temp"] = _float(cfg["tts_temp"], 0.8, 0.1, 2.0)
    cfg["tts_eos_threshold"] = _float(cfg["tts_eos_threshold"], -4.0, -10.0, 0.0)
    cfg["tts_lsd_decode_steps"] = _int(cfg["tts_lsd_decode_steps"], 1, 1, 64)
    cfg["tts_frames_after_eos"] = _int(cfg["tts_frames_after_eos"], 8, 0, 128)
    cfg["tts_request_timeout_s"] = _float(cfg["tts_request_timeout_s"], 120.0, 5.0, 600.0)
    cfg["tts_chunk_mode"] = str(cfg["tts_chunk_mode"]).lower()
    if cfg["tts_chunk_mode"] not in {"paragraph", "sentence"}:
        cfg["tts_chunk_mode"] = "paragraph"
    cfg["tts_first_chunk_chars"] = _int(cfg["tts_first_chunk_chars"], 220, 40, 2000)
    cfg["tts_max_chunk_chars"] = _int(cfg["tts_max_chunk_chars"], 700, 120, 4000)
    cfg["tts_first_chunk_chars"] = min(cfg["tts_first_chunk_chars"], cfg["tts_max_chunk_chars"])
    cfg["tts_inter_chunk_pause_ms"] = _int(cfg["tts_inter_chunk_pause_ms"], 200, 0, 2000)
    cfg["tts_normalize_text"] = bool(cfg["tts_normalize_text"])
    cfg["tts_strip_markdown"] = bool(cfg["tts_strip_markdown"])
    cfg["stt_enabled"] = bool(cfg["stt_enabled"])
    cfg["stt_provider"] = str(cfg["stt_provider"] or "parakeet")
    cfg["stt_endpoint"] = str(cfg["stt_endpoint"] or "").strip().rstrip("/")
    cfg["soniox_api_key"] = str(cfg["soniox_api_key"] or "").strip()
    cfg["stt_threads"] = _threads(cfg["stt_threads"])
    cfg["stt_language"] = str(cfg["stt_language"] or "en")
    cfg["stt_model_path"] = str(PARAKEET_GGUF_PATH)
    cfg["stt_worker_binary"] = str(cfg["stt_worker_binary"] or "")
    cfg["stt_request_timeout_s"] = _float(cfg["stt_request_timeout_s"], 120.0, 5.0, 600.0)
    cfg["stt_hotwords_file"] = str(cfg["stt_hotwords_file"] or DICTIONARY_FILE)
    cfg["stt_hotwords_score"] = _float(cfg["stt_hotwords_score"], 1.5, 0.0, 10.0)
    cfg["endpoint_extend_grace_ms"] = _int(cfg["endpoint_extend_grace_ms"], 350, 0, 2000)
    cfg["vad_silence_timeout_ms"] = _int(cfg["vad_silence_timeout_ms"], 700, 100, 5000)
    cfg["vad_min_speech_ms"] = _int(cfg["vad_min_speech_ms"], 300, 50, 2000)
    cfg["vad_preroll_ms"] = _int(cfg["vad_preroll_ms"], 1500, 250, 3000)
    cfg["vad_energy_threshold"] = _float(cfg["vad_energy_threshold"], 0.015, 0.001, 0.25)
    cfg["vad_neural_enabled"] = bool(cfg["vad_neural_enabled"])
    cfg["vad_speech_probability"] = _float(cfg["vad_speech_probability"], 0.5, 0.05, 0.95)
    cfg["vad_negative_probability"] = _float(cfg["vad_negative_probability"], 0.35, 0.01, 0.9)
    cfg["vad_negative_probability"] = min(
        cfg["vad_speech_probability"], cfg["vad_negative_probability"]
    )
    cfg["smart_turn_enabled"] = bool(cfg["smart_turn_enabled"])
    cfg["smart_turn_threshold"] = _float(cfg["smart_turn_threshold"], 0.5, 0.05, 0.95)
    cfg["smart_turn_prewarm"] = bool(cfg["smart_turn_prewarm"])
    cfg["barge_in_duck_gain"] = _float(cfg["barge_in_duck_gain"], 0.18, 0.0, 1.0)
    cfg["barge_in_commit_ms"] = _int(cfg["barge_in_commit_ms"], 850, 250, 2500)
    cfg["barge_in_short_silence_ms"] = _int(cfg["barge_in_short_silence_ms"], 320, 100, 1500)
    cfg["speaker_matching_enabled"] = bool(cfg["speaker_matching_enabled"])
    cfg["speaker_active_profile"] = str(cfg["speaker_active_profile"] or "")
    cfg["speaker_threshold"] = _float(cfg["speaker_threshold"], 0.65, 0.1, 0.99)
    cfg["speaker_min_seconds"] = _float(cfg["speaker_min_seconds"], 0.9, 0.25, 10.0)
    cfg["speaker_profiles_dir"] = str(SPEAKERS_DIR)
    return cfg


def get_config(agent=None, include_secrets: bool = False) -> dict[str, Any]:
    del include_secrets
    try:
        from helpers import plugins
        raw = plugins.get_plugin_config(PLUGIN_NAME, agent=agent) or {}
    except Exception:
        raw = {}
    return normalize_config(raw)
