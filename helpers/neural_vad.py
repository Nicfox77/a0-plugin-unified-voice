"""Managed Silero VAD v6.2 streaming ONNX inference."""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from usr.plugins.unified_voice.helpers.paths import MODELS_DIR


MODEL_VERSION = "v6.2.1"
MODEL_REVISION = "7e30209a3e901f9842f81b225f3e93d8199902b1"
MODEL_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/"
    f"{MODEL_REVISION}/src/silero_vad/data/silero_vad.onnx"
)
MODEL_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
MODEL_PATH = MODELS_DIR / "silero-vad" / "silero_vad.onnx"
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64

_session: Any | None = None
_session_lock = threading.Lock()
_load_error = ""


def ensure_model(download: bool = True) -> Path | None:
    if MODEL_PATH.is_file():
        return MODEL_PATH
    if not download:
        return None
    import httpx

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = MODEL_PATH.with_suffix(".onnx.tmp")
    with httpx.stream("GET", MODEL_URL, timeout=60, follow_redirects=True) as response:
        response.raise_for_status()
        digest = hashlib.sha256()
        with temporary.open("wb") as output:
            for chunk in response.iter_bytes():
                if chunk:
                    digest.update(chunk)
                    output.write(chunk)
    if digest.hexdigest() != MODEL_SHA256:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Silero VAD model checksum mismatch")
    os.replace(temporary, MODEL_PATH)
    return MODEL_PATH


def load(download: bool = True) -> Any | None:
    global _session, _load_error
    if _session is not None:
        return _session
    with _session_lock:
        if _session is not None:
            return _session
        try:
            import onnxruntime as ort

            path = ensure_model(download=download)
            if path is None:
                return None
            options = ort.SessionOptions()
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.inter_op_num_threads = 1
            options.intra_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            _session = ort.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            _load_error = ""
        except Exception as exc:
            _load_error = str(exc)
            return None
    return _session


class SileroVadStream:
    """Per-audio-stream recurrent state over one shared ONNX session."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        self.pending = np.array([], dtype=np.float32)
        self.last_probability = 0.0

    def process(self, samples: np.ndarray) -> float | None:
        session = load(download=False)
        if session is None:
            return None
        incoming = np.asarray(samples, dtype=np.float32).reshape(-1)
        if incoming.size:
            self.pending = np.concatenate([self.pending, incoming])
        probabilities: list[float] = []
        while self.pending.size >= FRAME_SAMPLES:
            frame = self.pending[:FRAME_SAMPLES]
            self.pending = self.pending[FRAME_SAMPLES:]
            model_input = np.concatenate([self.context.reshape(-1), frame]).reshape(1, -1)
            output, self.state = session.run(
                None,
                {
                    "input": model_input.astype(np.float32, copy=False),
                    "state": self.state,
                    "sr": np.asarray(16000, dtype=np.int64),
                },
            )
            self.context = frame[-CONTEXT_SAMPLES:].reshape(1, -1)
            self.last_probability = float(np.asarray(output).reshape(-1)[0])
            probabilities.append(self.last_probability)
        return max(probabilities) if probabilities else self.last_probability


def status() -> dict[str, Any]:
    return {
        "model": f"Silero VAD {MODEL_VERSION}",
        "path": str(MODEL_PATH),
        "installed": MODEL_PATH.is_file(),
        "loaded": _session is not None,
        "error": _load_error,
    }
