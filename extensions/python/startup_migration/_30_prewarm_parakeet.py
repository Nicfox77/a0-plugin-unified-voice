"""Start the persistent Parakeet worker when Agent Zero boots."""
from __future__ import annotations

import threading

from helpers.extension import Extension
from helpers.print_style import PrintStyle


_thread: threading.Thread | None = None


class PrewarmPersistentParakeet(Extension):
    def execute(self, **kwargs):
        global _thread
        if _thread and _thread.is_alive():
            return
        _thread = threading.Thread(
            target=_prewarm,
            name="rin-parakeet-startup-prewarm",
            daemon=True,
        )
        _thread.start()


def _prewarm() -> None:
    try:
        from usr.plugins.unified_voice.helpers import runtime_config
        from usr.plugins.unified_voice.helpers.stt_worker import get_worker
        config = runtime_config.get_config()
        if config.get("stt_provider", "parakeet") != "parakeet":
            return True
        worker = get_worker(config)
        PrintStyle.info(
            "unified_voice: persistent Parakeet ready "
            f"(backend={worker.info.get('backend')}, model={worker.info.get('variant')})"
        )
    except Exception as exc:
        PrintStyle.warning("unified_voice: Parakeet startup prewarm failed:", exc)
