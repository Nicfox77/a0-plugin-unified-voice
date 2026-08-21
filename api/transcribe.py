from __future__ import annotations

import base64
import tempfile
from pathlib import Path

from helpers.api import ApiHandler, Request, Response


class Transcribe(ApiHandler):
    async def process(self, input: dict, request: Request) -> dict | Response:
        del request
        path = str(input.get("path") or "").strip()
        temporary: Path | None = None
        if not path and input.get("audio_base64"):
            try:
                payload = str(input["audio_base64"]).split(",", 1)[-1]
                with tempfile.NamedTemporaryFile(suffix=str(input.get("suffix") or ".wav"), delete=False) as stream:
                    stream.write(base64.b64decode(payload, validate=True))
                    temporary = Path(stream.name)
                path = str(temporary)
            except Exception as exc:
                return Response(status=400, response=f"Invalid audio payload: {exc}")
        if not path:
            return Response(status=400, response="path or audio_base64 is required")
        try:
            from usr.plugins.unified_voice.helpers import stt_engine
            from usr.plugins.unified_voice.helpers import runtime_config
            provider = runtime_config.get_config().get("stt_provider", "parakeet")
            return {"ok": True, "text": stt_engine.transcribe(path), "provider": provider}
        except FileNotFoundError as exc:
            return Response(status=404, response=str(exc))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
