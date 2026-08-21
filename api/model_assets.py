from __future__ import annotations

from helpers.api import ApiHandler, Request, Response


class ModelAssets(ApiHandler):
    async def process(self, input: dict, request: Request) -> dict | Response:
        action = str(input.get("action") or "status").strip().lower()
        try:
            from usr.plugins.unified_voice.helpers import model_assets

            if action == "status":
                return {"ok": True, "models": model_assets.all_status()}

            if action == "install":
                target = str(input.get("target") or "").strip().lower()
                if target:
                    installed = {target: model_assets.install_model(target)}
                else:
                    installed = {"parakeet": model_assets.install_model("parakeet")}
                return {
                    "ok": True,
                    "installed": installed,
                    "models": model_assets.all_status(),
                }
        except ValueError as exc:
            return Response(status=400, response=str(exc))
        except FileNotFoundError as exc:
            return Response(status=404, response=str(exc))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        return Response(status=400, response=f"Unknown action: {action}")
