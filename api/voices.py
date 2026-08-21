from __future__ import annotations

from helpers.api import ApiHandler, Request, Response


class Voices(ApiHandler):
    async def process(self, input: dict, request: Request) -> dict | Response:
        action = str(input.get("action") or "list").strip().lower()
        try:
            if action.startswith("minimax_"):
                from usr.plugins.unified_voice.helpers import minimax_voices
                if action in {"minimax_list", "minimax_status"}:
                    return minimax_voices.list_voices()
                if action == "minimax_set_default":
                    return minimax_voices.set_default(str(input.get("voice_id") or ""))
                if action == "minimax_clone_upload":
                    return minimax_voices.clone_upload(
                        str(input.get("voice_id") or input.get("name") or ""),
                        str(input.get("audio_base64") or input.get("wav_base64") or ""),
                        str(input.get("filename") or input.get("label") or "voice.wav"),
                        bool(input.get("set_default", True)),
                    )
                if action == "minimax_design":
                    return minimax_voices.design(
                        str(input.get("prompt") or ""), str(input.get("preview_text") or ""),
                        str(input.get("voice_id") or ""), bool(input.get("set_default", True)),
                    )
            from usr.plugins.unified_voice.helpers import voice_library

            if action in {"list", "status"}:
                return voice_library.build_payload()

            if action == "set_default":
                return voice_library.set_default_voice(
                    voice_path=str(input.get("voice_path") or "").strip(),
                    name=str(input.get("name") or "").strip(),
                    reload_worker=bool(input.get("reload_worker", False)),
                )

            if action == "delete":
                name = str(input.get("name") or "").strip()
                if not name:
                    return Response(status=400, response="Missing voice name")
                return voice_library.delete_voice(
                    name=name,
                    allow_active=bool(input.get("allow_active", False)),
                )

            if action == "clone_upload":
                return voice_library.clone_voice_from_upload(
                    name=str(input.get("name") or "").strip(),
                    wav_base64=str(input.get("wav_base64") or "").strip(),
                    label=str(input.get("label") or "browser").strip() or "browser",
                    overwrite=bool(input.get("overwrite", False)),
                    set_default=bool(input.get("set_default", True)),
                )

            if action == "clone":
                return voice_library.clone_voice_from_wav(
                    name=str(input.get("name") or "").strip(),
                    wav_path=str(input.get("wav_path") or "").strip(),
                    label=str(input.get("label") or "recording").strip() or "recording",
                    overwrite=bool(input.get("overwrite", False)),
                    set_default=bool(input.get("set_default", True)),
                )

            if action == "preview":
                return voice_library.synthesize_preview(
                    text=str(input.get("text") or "").strip(),
                    voice_path=str(input.get("voice_path") or "").strip(),
                    name=str(input.get("name") or "").strip(),
                )
        except ValueError as exc:
            return Response(status=400, response=str(exc))
        except FileExistsError as exc:
            return Response(status=409, response=str(exc))
        except FileNotFoundError as exc:
            return Response(status=404, response=str(exc))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        return Response(status=400, response=f"Unknown action: {action}")
