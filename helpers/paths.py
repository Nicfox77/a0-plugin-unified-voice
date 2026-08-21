"""Stable storage paths for the offline unified voice plugin."""
from __future__ import annotations

import os
from pathlib import Path

from helpers import files

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
USER_ROOT = Path(files.get_abs_path(files.USER_DIR))
CACHE_DIR = USER_ROOT / ".cache" / "unified_voice"
MODELS_DIR = CACHE_DIR / "models"
VENV_DIR = CACHE_DIR / "venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
BIN_DIR = CACHE_DIR / "bin"
PARAKEET_GGUF_DIR = MODELS_DIR / "parakeet_unified_gguf"
PARAKEET_GGUF_PATH = PARAKEET_GGUF_DIR / "parakeet-unified-en-0.6b-Q8_0.gguf"
PARAKEET_WORKER_BIN = BIN_DIR / "rin-parakeet-worker"
SMART_TURN_DIR = MODELS_DIR / "smart-turn"

DATA_DIR = USER_ROOT / "voices" / "unified_voice"
VOICES_DIR = DATA_DIR / "voices"
SPEAKERS_DIR = DATA_DIR / "speakers"
DICTIONARY_FILE = DATA_DIR / "custom_dictionary.txt"
TOGGLE_STATE_FILE = USER_ROOT / "state" / "unified_voice-toggle-state.json"

# Read-only migration sources. They intentionally retain the historical names.
LEGACY_DATA_DIRS = (
    USER_ROOT / ".local" / "share" / "_rin_voice",
    USER_ROOT / ".local" / "share" / "voice_gateway",
)
LEGACY_VOICES_DIR = LEGACY_DATA_DIRS[1] / "voices"
LEGACY_ENROLLMENTS_DIR = LEGACY_DATA_DIRS[1] / "models" / "enrollments"


def ensure_data_dirs() -> None:
    for directory in (
        CACHE_DIR,
        MODELS_DIR,
        VENV_DIR,
        BIN_DIR,
        PARAKEET_GGUF_DIR,
        SMART_TURN_DIR,
        DATA_DIR,
        VOICES_DIR,
        SPEAKERS_DIR,
        TOGGLE_STATE_FILE.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def legacy_cache_candidates() -> tuple[Path, ...]:
    return tuple(path for path in LEGACY_DATA_DIRS if path.exists())
