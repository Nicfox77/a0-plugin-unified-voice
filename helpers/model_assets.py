"""Parakeet model and native worker asset migration/status."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from usr.plugins.unified_voice.helpers.paths import (
    LEGACY_DATA_DIRS,
    PARAKEET_GGUF_PATH,
    PARAKEET_WORKER_BIN,
    USER_ROOT,
    ensure_data_dirs,
)

PARAKEET_REPO = "handy-computer/parakeet-unified-en-0.6b-gguf"
PARAKEET_REVISION = "7e948f21b7bdbac698d3318db9d350f1096f3b6c"


def _seed_roots() -> list[Path]:
    roots: list[Path] = []
    if value := os.environ.get("UNIFIED_VOICE_MODEL_SEED_DIR"):
        roots.append(Path(value).expanduser())
    roots.extend(path / "models" for path in LEGACY_DATA_DIRS)
    roots.append(USER_ROOT / "workdir" / "stt-bench" / "models")
    return roots


def _find_model() -> Path | None:
    names = ("parakeet_unified_gguf", "parakeet-unified-en-0.6b-gguf")
    for root in _seed_roots():
        for name in names:
            candidate = root / name / PARAKEET_GGUF_PATH.name
            if candidate.is_file():
                return candidate
    return None


def _find_worker() -> Path | None:
    for root in LEGACY_DATA_DIRS:
        candidate = root / "bin" / "rin-parakeet-worker"
        if candidate.is_file():
            return candidate
    return None


def _download_model() -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(
        PARAKEET_REPO,
        filename=PARAKEET_GGUF_PATH.name,
        revision=PARAKEET_REVISION,
    ))


def _build_worker() -> Path:
    cargo = shutil.which("cargo")
    if not cargo:
        raise FileNotFoundError(
            "Local Parakeet needs Cargo to build its bundled worker. "
            "Use remote_parakeet with the shipped companion service on stock images without Cargo."
        )
    source = Path(__file__).resolve().parents[1] / "worker" / "parakeet_worker"
    subprocess.check_call([cargo, "build", "--locked", "--release"], cwd=str(source))
    binary = source / "target" / "release" / "rin-parakeet-worker"
    if not binary.is_file():
        raise FileNotFoundError(f"Parakeet worker build did not produce {binary}")
    return binary


def model_status(key: str = "parakeet") -> dict[str, Any]:
    if key == "silero_vad":
        from usr.plugins.unified_voice.helpers.neural_vad import status
        current = status()
        return {"key": "silero_vad", "label": "Silero VAD v6.2", **current}
    if key == "smart_turn":
        from usr.plugins.unified_voice.helpers.turn_detection import status
        current = status()
        return {"key": "smart_turn", "label": "Smart Turn v3.2 CPU", **current}
    if key != "parakeet":
        raise ValueError(f"Unknown managed model: {key}")
    return {
        "key": "parakeet",
        "label": "Parakeet Unified EN 0.6B Q8 GGUF",
        "path": str(PARAKEET_GGUF_PATH.parent),
        "installed": PARAKEET_GGUF_PATH.is_file() and PARAKEET_WORKER_BIN.is_file(),
        "missing": [
            name
            for name, path in ((PARAKEET_GGUF_PATH.name, PARAKEET_GGUF_PATH), ("rin-parakeet-worker", PARAKEET_WORKER_BIN))
            if not path.is_file()
        ],
        "source_available": True,
    }


def all_status() -> dict[str, dict[str, Any]]:
    return {
        "parakeet": model_status(),
        "silero_vad": model_status("silero_vad"),
        "smart_turn": model_status("smart_turn"),
    }


def install_model(key: str = "parakeet") -> dict[str, Any]:
    if key == "silero_vad":
        from usr.plugins.unified_voice.helpers import neural_vad
        neural_vad.ensure_model(download=True)
        return model_status("silero_vad")
    if key == "smart_turn":
        from usr.plugins.unified_voice.helpers.turn_detection import SmartTurnDetector
        SmartTurnDetector.get().ensure_model(download=True)
        return model_status("smart_turn")
    if key != "parakeet":
        raise ValueError(f"Unknown managed model: {key}")
    ensure_data_dirs()
    model = _find_model()
    worker = _find_worker()
    if not PARAKEET_GGUF_PATH.exists():
        if model is None:
            model = _download_model()
        shutil.copy2(model, PARAKEET_GGUF_PATH)
    if not PARAKEET_WORKER_BIN.exists():
        if worker is None:
            worker = _build_worker()
        shutil.copy2(worker, PARAKEET_WORKER_BIN)
        PARAKEET_WORKER_BIN.chmod(0o755)
    return model_status()


def install_required_for_provider(provider: str = "parakeet", punctuate: bool = False) -> dict[str, dict[str, Any]]:
    del provider, punctuate
    return {"parakeet": install_model()}


def ensure_provider_assets(config: dict[str, Any] | None = None) -> None:
    del config
    if not model_status()["installed"]:
        install_model()
