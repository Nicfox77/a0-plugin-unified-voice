"""Lazy CPU Smart Turn endpoint classifier with a no-fail VAD fallback."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from usr.plugins.unified_voice.helpers.paths import MODELS_DIR


logger = logging.getLogger("unified_voice.turn_detection")
MODEL_REPO = "pipecat-ai/smart-turn-v3"
MODEL_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
MODEL_FILE = "smart-turn-v3.2-cpu.onnx"
MODEL_PATH = MODELS_DIR / "smart-turn" / MODEL_FILE


class SmartTurnDetector:
    _instance: "SmartTurnDetector | None" = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._load_lock = threading.Lock()
        self._session: Any | None = None
        self._extractor: Any | None = None
        self.error = ""

    @classmethod
    def get(cls) -> "SmartTurnDetector":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def ensure_model(self, download: bool = True) -> Path | None:
        if MODEL_PATH.is_file():
            return MODEL_PATH
        if not download:
            return None
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            MODEL_REPO,
            filename=MODEL_FILE,
            revision=MODEL_REVISION,
        )
        source = Path(cached)
        try:
            MODEL_PATH.symlink_to(source)
        except FileExistsError:
            pass
        except OSError:
            import shutil
            shutil.copy2(source, MODEL_PATH)
        return MODEL_PATH

    def load(self, download: bool = True) -> bool:
        if self._session is not None:
            return True
        with self._load_lock:
            if self._session is not None:
                return True
            try:
                import onnxruntime as ort
                from transformers import WhisperFeatureExtractor

                path = self.ensure_model(download=download)
                if path is None:
                    return False
                options = ort.SessionOptions()
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                options.inter_op_num_threads = 1
                options.intra_op_num_threads = 1
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(
                    str(path), sess_options=options, providers=["CPUExecutionProvider"]
                )
                self._extractor = WhisperFeatureExtractor(chunk_length=8)
                self.error = ""
                return True
            except Exception as exc:
                self.error = str(exc)
                logger.warning("Smart Turn unavailable; using silence endpointing: %s", exc)
                return False

    def predict(self, audio: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
        if not self.load(download=True):
            return {"complete": True, "probability": None, "fallback": True, "error": self.error}
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        max_samples = 8 * 16000
        samples = samples[-max_samples:]
        if len(samples) < max_samples:
            samples = np.pad(samples, (max_samples - len(samples), 0))
        inputs = self._extractor(
            samples,
            sampling_rate=16000,
            return_tensors="np",
            padding="max_length",
            max_length=max_samples,
            truncation=True,
            do_normalize=True,
        )
        features = np.expand_dims(inputs.input_features.squeeze(0).astype(np.float32), axis=0)
        probability = float(self._session.run(None, {"input_features": features})[0][0].item())
        return {"complete": probability >= threshold, "probability": probability, "fallback": False}


def status() -> dict[str, Any]:
    detector = SmartTurnDetector.get()
    return {
        "model": MODEL_FILE,
        "path": str(MODEL_PATH),
        "installed": MODEL_PATH.exists(),
        "loaded": detector._session is not None,
        "error": detector.error,
    }
