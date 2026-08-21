"""Managed isolated runtime for local Pocket TTS."""
from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

from usr.plugins.unified_voice.helpers.paths import PLUGIN_ROOT, VENV_DIR, VENV_PYTHON, ensure_data_dirs


_lock = threading.Lock()
_thread: threading.Thread | None = None
RUNTIME_REQUIREMENTS = PLUGIN_ROOT / "requirements-runtime.txt"


def local_tts_ready() -> bool:
    if not VENV_PYTHON.is_file():
        return False
    result = subprocess.run(
        [str(VENV_PYTHON), "-c", "import pocket_tts"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.returncode == 0


def ensure_local_tts() -> dict:
    if local_tts_ready():
        return {"ok": True, "installed": False, "python": str(VENV_PYTHON)}
    with _lock:
        if local_tts_ready():
            return {"ok": True, "installed": False, "python": str(VENV_PYTHON)}
        ensure_data_dirs()
        if not VENV_PYTHON.exists():
            subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])
        subprocess.check_call([str(VENV_PYTHON), "-m", "pip", "install", "--upgrade", "pip"])
        subprocess.check_call([
            str(VENV_PYTHON), "-m", "pip", "install",
            "--index-url", "https://download.pytorch.org/whl/cpu", "torch>=2.5",
        ])
        subprocess.check_call([
            str(VENV_PYTHON), "-m", "pip", "install", "-r", str(RUNTIME_REQUIREMENTS)
        ])
        if not local_tts_ready():
            raise RuntimeError("Pocket TTS isolated runtime did not pass its import check")
        return {"ok": True, "installed": True, "python": str(VENV_PYTHON)}


def ensure_for_config() -> dict:
    from usr.plugins.unified_voice.helpers import runtime_config
    config = runtime_config.get_config()
    if config.get("tts_provider") != "pocket_tts":
        return {"ok": True, "skipped": "configured TTS is external or cloud"}
    return ensure_local_tts()


def ensure_async() -> threading.Thread | None:
    global _thread
    if _thread and _thread.is_alive():
        return _thread
    _thread = threading.Thread(target=ensure_for_config, name="unified-voice-runtime", daemon=True)
    _thread.start()
    return _thread
