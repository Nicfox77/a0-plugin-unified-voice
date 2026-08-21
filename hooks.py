"""Config normalization and reversible ownership of built-in speech toggles."""
from __future__ import annotations

import json
import importlib
import importlib.util
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from helpers import files
from usr.plugins.unified_voice.helpers import runtime_config
from usr.plugins.unified_voice.helpers.paths import TOGGLE_STATE_FILE, ensure_data_dirs

REPLACED_PLUGINS = ("_kokoro_tts", "_whisper_stt")
_ROOT = Path(__file__).resolve().parent
_REQUIREMENTS = _ROOT / "requirements.txt"
_DEPENDENCY_LOCK = threading.Lock()


def _dependencies_available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("onnxruntime", "transformers", "huggingface_hub"))


def _install_requirements() -> None:
    uv = shutil.which("uv")
    command = (
        [uv, "pip", "install", "--python", sys.executable, "-r", str(_REQUIREMENTS)]
        if uv else [sys.executable, "-m", "pip", "install", "-r", str(_REQUIREMENTS)]
    )
    subprocess.check_call(command, cwd=str(_ROOT))


def ensure_dependencies(raise_on_error: bool = True, force: bool = False) -> dict:
    if not force and _dependencies_available():
        return {"ok": True, "installed": False}
    with _DEPENDENCY_LOCK:
        if not force and _dependencies_available():
            return {"ok": True, "installed": False}
        try:
            _install_requirements()
            importlib.invalidate_caches()
            if not _dependencies_available():
                raise RuntimeError("Unified Voice dependencies remain unavailable after installation")
            return {"ok": True, "installed": True}
        except Exception as exc:
            if raise_on_error:
                raise RuntimeError(f"Unified Voice dependency installation failed: {exc}") from exc
            return {"ok": False, "error": str(exc)}


def install() -> dict:
    result = ensure_dependencies(raise_on_error=True, force=True)
    from usr.plugins.unified_voice.helpers.runtime_manager import ensure_async
    ensure_async()
    return result


def pre_update() -> dict:
    return ensure_dependencies(raise_on_error=True, force=True)


def get_plugin_config(default=None, **kwargs):
    del kwargs
    return runtime_config.normalize_config(default or {})


def save_plugin_config(default=None, settings=None, **kwargs):
    del kwargs
    return runtime_config.normalize_config(settings or default or {})


def claim_builtin_speech() -> None:
    from helpers import plugins

    ensure_data_dirs()
    if TOGGLE_STATE_FILE.exists():
        return
    states = {name: plugins.get_toggle_state(name) for name in REPLACED_PLUGINS}
    TOGGLE_STATE_FILE.write_text(json.dumps({"owned": True, "states": states}, indent=2) + "\n", encoding="utf-8")
    for name in REPLACED_PLUGINS:
        root = files.get_abs_path(files.USER_DIR, files.PLUGINS_DIR, name)
        files.make_dirs(files.get_abs_path(root, ".toggle-0"))
        files.delete_file(files.get_abs_path(root, ".toggle-1"))
        files.write_file(files.get_abs_path(root, ".toggle-0"), "")


def uninstall(**kwargs) -> None:
    del kwargs
    if not TOGGLE_STATE_FILE.exists():
        return
    try:
        state = json.loads(TOGGLE_STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return
    if not state.get("owned"):
        return
    for name, previous in (state.get("states") or {}).items():
        root = files.get_abs_path(files.USER_DIR, files.PLUGINS_DIR, name)
        files.delete_file(files.get_abs_path(root, ".toggle-0"))
        files.delete_file(files.get_abs_path(root, ".toggle-1"))
        if previous == "disabled":
            files.write_file(files.get_abs_path(root, ".toggle-0"), "")
        elif previous == "enabled":
            files.write_file(files.get_abs_path(root, ".toggle-1"), "")
    TOGGLE_STATE_FILE.unlink(missing_ok=True)
