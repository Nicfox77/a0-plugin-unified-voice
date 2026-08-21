"""
Speaker identification and verification using sherpa-onnx speaker embeddings.

Uses the 3D-Speaker ERES2Net model to extract 192-dimensional embeddings
and compare them against enrolled speaker profiles using cosine similarity.
"""
from __future__ import annotations

import logging
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

from usr.plugins.unified_voice.helpers.paths import MODELS_DIR, SPEAKERS_DIR

DEFAULT_MODEL = str(MODELS_DIR / "3d-speaker" / "speaker.onnx")
DEFAULT_THRESHOLD = 0.6
DEFAULT_MIN_DURATION_S = 1.0
DEFAULT_ENROLLMENT_DIR = str(SPEAKERS_DIR)


class SpeakerManager:
    """Manages speaker embedding extraction, enrollment, and verification."""

    _instance: "SpeakerManager | None" = None
    _lock = threading.Lock()

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        num_threads: int = 2,
        threshold: float = DEFAULT_THRESHOLD,
        min_duration_s: float = DEFAULT_MIN_DURATION_S,
    ):
        import sherpa_onnx

        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=model_path,
                num_threads=num_threads,
                debug=False,
            )
        )
        self._dim = self._extractor.dim
        self._manager = sherpa_onnx.SpeakerEmbeddingManager(self._dim)
        self._threshold = threshold
        self._min_duration_s = min_duration_s
        self._enrolled: dict[str, np.ndarray] = {}
        self._extract_lock = threading.RLock()
        logger.info(
            "SpeakerManager loaded (dim=%d, threshold=%.2f, min_dur=%.1fs)",
            self._dim,
            self._threshold,
            self._min_duration_s,
        )

    @classmethod
    def get(cls, **kwargs: Any) -> "SpeakerManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def threshold(self) -> float:
        return self._threshold

    def extract_embedding(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        min_duration_s: float | None = None,
    ) -> np.ndarray | None:
        """Extract speaker embedding from audio samples."""
        duration = len(samples) / sample_rate
        minimum = self._min_duration_s if min_duration_s is None else float(min_duration_s)
        if duration < minimum:
            logger.debug("Audio too short for embedding (%.1fs < %.1fs)", duration, minimum)
            return None

        with self._extract_lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(sample_rate, samples.astype(np.float32))
            stream.input_finished()
            emb = np.array(self._extractor.compute(stream), dtype=np.float32)
        return emb

    def enroll(self, name: str, samples: np.ndarray, sample_rate: int = 16000) -> bool:
        """Enroll a speaker profile from audio samples."""
        emb = self.extract_embedding(samples, sample_rate)
        if emb is None:
            return False
        self._enrolled[name] = emb
        logger.info("Enrolled speaker '%s' (embedding dim=%d)", name, self._dim)
        return True

    def enroll_from_embeddings(self, name: str, embeddings: list[np.ndarray]) -> bool:
        """Enroll from pre-computed embeddings (e.g., from multiple phrases)."""
        if not embeddings:
            return False
        avg = np.mean(embeddings, axis=0)
        avg = avg / (np.linalg.norm(avg) + 1e-8)
        self._enrolled[name] = avg
        logger.info("Enrolled speaker '%s' from %d embeddings", name, len(embeddings))
        return True

    def load_enrollments(self, directory: str = DEFAULT_ENROLLMENT_DIR) -> int:
        """Load persisted 192-dimensional profiles from JSON files."""
        root = Path(directory).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        loaded = 0
        for path in sorted(root.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                name = str(data.get("name") or path.stem).strip()
                candidates = []
                if isinstance(data.get("embedding"), list):
                    candidates.append(np.asarray(data["embedding"], dtype=np.float32))
                for recording in data.get("recordings") or []:
                    if isinstance(recording, dict) and isinstance(recording.get("embedding"), list):
                        candidates.append(np.asarray(recording["embedding"], dtype=np.float32))
                compatible = [item.reshape(-1) for item in candidates if item.size == self._dim]
                if compatible and self.enroll_from_embeddings(name, compatible):
                    loaded += 1
            except Exception as exc:
                logger.warning("Failed to load speaker profile %s: %s", path, exc)
        logger.info("Loaded %d ERES2Net speaker profile(s) from %s", loaded, root)
        return loaded

    def save_enrollment(self, name: str, directory: str = DEFAULT_ENROLLMENT_DIR) -> Path:
        """Persist an enrolled profile atomically as JSON."""
        embedding = self._enrolled.get(name)
        if embedding is None:
            raise ValueError(f"Speaker '{name}' is not enrolled")
        root = Path(directory).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "speaker"
        path = root / f"{safe_name}.json"
        tmp = root / f".{safe_name}.{os.getpid()}.tmp"
        payload = {
            "name": name,
            "provider": "3d-speaker-eres2net",
            "dim": self._dim,
            "embedding": embedding.astype(float).tolist(),
        }
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path

    def verify_profile(
        self,
        name: str,
        samples: np.ndarray,
        sample_rate: int = 16000,
        threshold: float | None = None,
        min_duration_s: float | None = None,
    ) -> dict[str, Any]:
        """Verify audio against one configured profile."""
        profile = self._enrolled.get(name)
        effective_threshold = self._threshold if threshold is None else float(threshold)
        if profile is None:
            return {
                "accepted": False,
                "profile": name,
                "score": 0.0,
                "threshold": effective_threshold,
                "error": f"No ERES2Net enrollment for {name}",
            }
        embedding = self.extract_embedding(samples, sample_rate, min_duration_s)
        if embedding is None:
            return {
                "accepted": False,
                "profile": name,
                "score": 0.0,
                "threshold": effective_threshold,
                "error": "Audio is too short for speaker verification",
            }
        score = cosine_similarity(embedding, profile)
        return {
            "accepted": score >= effective_threshold,
            "profile": name,
            "score": score,
            "threshold": effective_threshold,
        }

    def verify(self, samples: np.ndarray, sample_rate: int = 16000) -> tuple[str | None, float]:
        """
        Verify speaker against enrolled profiles.

        Returns (matched_name, similarity_score) or (None, best_score) if no match.
        """
        if not self._enrolled:
            return None, 0.0

        emb = self.extract_embedding(samples, sample_rate)
        if emb is None:
            return None, 0.0

        emb_norm = emb / (np.linalg.norm(emb) + 1e-8)
        best_name = None
        best_score = -1.0

        for name, profile in self._enrolled.items():
            profile_norm = profile / (np.linalg.norm(profile) + 1e-8)
            score = float(np.dot(emb_norm, profile_norm))
            if score > best_score:
                best_score = score
                best_name = name

        if best_score >= self._threshold:
            return best_name, best_score
        return None, best_score

    @property
    def enrolled_speakers(self) -> list[str]:
        return list(self._enrolled.keys())

    def get_embedding(self, name: str) -> np.ndarray | None:
        embedding = self._enrolled.get(name)
        return embedding.copy() if embedding is not None else None

    def remove_speaker(self, name: str) -> bool:
        return self._enrolled.pop(name, None) is not None

    def clear(self) -> None:
        self._enrolled.clear()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8))
