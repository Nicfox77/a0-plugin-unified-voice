from __future__ import annotations

from helpers.api import ApiHandler, Request, Response


class Synthesize(ApiHandler):
    async def process(self, input: dict, request: Request) -> dict | Response:
        del request
        text = str(input.get("text") or "").strip()
        if not text:
            return Response(status=400, response="text is required")
        try:
            from usr.plugins.unified_voice.helpers import voice_library
            return voice_library.synthesize_preview(
                text=text,
                voice_path=str(input.get("voice_path") or ""),
                name=str(input.get("name") or ""),
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
