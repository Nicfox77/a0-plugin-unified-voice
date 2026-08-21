from __future__ import annotations

import numpy as np

from usr.plugins.unified_voice.helpers.speaker_manager import SpeakerManager


def _manager(dim: int = 3) -> SpeakerManager:
    manager = object.__new__(SpeakerManager)
    manager._dim = dim
    manager._threshold = 0.6
    manager._min_duration_s = 1.0
    manager._enrolled = {}
    return manager


def test_enrollments_round_trip_through_json(tmp_path) -> None:
    manager = _manager()
    manager.enroll_from_embeddings("nico", [np.array([1.0, 2.0, 3.0])])
    path = manager.save_enrollment("nico", str(tmp_path))

    restored = _manager()
    assert restored.load_enrollments(str(tmp_path)) == 1
    assert path.exists()
    assert restored.enrolled_speakers == ["nico"]
    assert restored.get_embedding("nico").shape == (3,)


def test_verify_profile_uses_configured_embedding_and_threshold() -> None:
    manager = _manager()
    manager._enrolled["nico"] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    manager.extract_embedding = lambda *_args, **_kwargs: np.array(
        [0.9, 0.1, 0.0], dtype=np.float32
    )

    result = manager.verify_profile(
        "nico",
        np.ones(16000, dtype=np.float32),
        threshold=0.8,
    )

    assert result["accepted"] is True
    assert result["score"] > 0.9
    assert result["threshold"] == 0.8
