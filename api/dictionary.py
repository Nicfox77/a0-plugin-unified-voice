from __future__ import annotations

from helpers.api import ApiHandler, Request, Response


class Dictionary(ApiHandler):
    async def process(self, input: dict, request: Request) -> dict | Response:
        del request
        from usr.plugins.unified_voice.helpers import dictionary

        action = str(input.get("action") or "get").lower()
        if action in {"get", "list"}:
            return {"ok": True, "terms": dictionary.read_terms()}
        if action == "save":
            terms = input.get("terms")
            if isinstance(terms, str):
                terms = terms.splitlines()
            if not isinstance(terms, list):
                return Response(status=400, response="terms must be a list or newline-separated string")
            return {"ok": True, "terms": dictionary.write_terms(terms)}
        return Response(status=400, response=f"Unknown action: {action}")
