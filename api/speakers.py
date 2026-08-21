from __future__ import annotations

import base64
import io
import json
import wave
from pathlib import Path

import numpy as np

from helpers.api import ApiHandler, Request, Response


def _audio(value: str) -> tuple[np.ndarray, int]:
    raw = base64.b64decode(value.split(",", 1)[-1], validate=True)
    with wave.open(io.BytesIO(raw), "rb") as stream:
        if stream.getsampwidth() != 2:
            raise ValueError("speaker samples must be 16-bit PCM WAV")
        rate = stream.getframerate()
        channels = stream.getnchannels()
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, rate


class Speakers(ApiHandler):
    async def process(self, input: dict, request: Request) -> dict | Response:
        del request
        from usr.plugins.unified_voice.helpers import runtime_config
        from usr.plugins.unified_voice.helpers.paths import SPEAKERS_DIR

        SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
        action = str(input.get("action") or "status").lower()
        if action == "status":
            profiles = []
            for path in sorted(SPEAKERS_DIR.glob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    profiles.append({"name": str(data.get("name") or path.stem), "path": str(path)})
                except Exception:
                    continue
            cfg = runtime_config.get_config()
            return {
                "ok": True,
                "profiles": profiles,
                "matching_enabled": cfg["speaker_matching_enabled"],
                "active_profile": cfg["speaker_active_profile"],
                "threshold": cfg["speaker_threshold"],
            }
        name = str(input.get("name") or "").strip()
        if not name:
            return Response(status=400, response="name is required")
        try:
            from usr.plugins.unified_voice.helpers.speaker_manager import SpeakerManager
            cfg = runtime_config.get_config()
            manager = SpeakerManager.get(
                threshold=cfg["speaker_threshold"],
                min_duration_s=cfg["speaker_min_seconds"],
            )
            manager.load_enrollments(str(SPEAKERS_DIR))
            if action == "delete":
                manager.remove_speaker(name)
                for path in SPEAKERS_DIR.glob("*.json"):
                    try:
                        if json.loads(path.read_text(encoding="utf-8")).get("name") == name:
                            path.unlink()
                    except Exception:
                        continue
                return {"ok": True, "deleted": name}
            samples, rate = _audio(str(input.get("audio_base64") or ""))
            if action == "enroll":
                if not manager.enroll(name, samples, rate):
                    return Response(status=400, response="Audio is too short for enrollment")
                path = manager.save_enrollment(name, str(SPEAKERS_DIR))
                return {"ok": True, "name": name, "path": str(path)}
            if action == "verify":
                return {"ok": True, **manager.verify_profile(name, samples, rate)}
        except (ValueError, FileNotFoundError) as exc:
            return Response(status=400, response=str(exc))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        return Response(status=400, response=f"Unknown action: {action}")
