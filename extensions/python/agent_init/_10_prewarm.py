"""
Prewarm both STT (persistent transcribe-cpp Parakeet) and TTS models on startup.

Uses agent_init (sync hook) to kick off prewarm in a daemon thread.
After prewarm, both models stay resident for the lifetime of the process.
"""
import importlib.util
import logging
import threading
import time
from pathlib import Path

logger = logging.getLogger("unified_voice.prewarm")

_PLUGIN_ROOT = Path(__file__).resolve().parents[3]
_prewarmed = False


def _load_helper(module_name: str, filename: str):
    file_path = _PLUGIN_ROOT / "helpers" / filename
    spec = importlib.util.spec_from_file_location(f"unified_voice.{module_name}", file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prewarm_stt():
    try:
        stt = _load_helper("stt_engine", "stt_engine.py")
        stt.prewarm()
        logger.info("configured STT provider prewarmed successfully")
        return True
    except Exception as exc:
        logger.warning("configured STT provider prewarm failed: %s", exc)
        return False


def _prewarm_tts():
    try:
        from usr.plugins.unified_voice.helpers import runtime_config
        if runtime_config.get_config().get("tts_provider", "pocket_tts") != "pocket_tts":
            return True
        tts = _load_helper("tts_worker", "tts_worker.py")
        tts.get_worker()
        logger.info("PocketTTS worker prewarmed successfully")
        return True
    except Exception as exc:
        logger.warning("PocketTTS worker prewarm failed: %s", exc)
        return False


def _prewarm_both():
    global _prewarmed
    t0 = time.perf_counter()
    logger.info("Starting unified_voice model prewarm...")
    stt_ok = _prewarm_stt()
    tts_ok = _prewarm_tts()
    elapsed = time.perf_counter() - t0
    logger.info(
        "unified_voice prewarm complete in %.1fs (STT=%s, TTS=%s)",
        elapsed, stt_ok, tts_ok,
    )


def main(ctx):
    """Sync agent_init hook — kick off prewarm in a daemon thread."""
    global _prewarmed
    if _prewarmed:
        return
    _prewarmed = True
    thread = threading.Thread(target=_prewarm_both, name="rin-voice-prewarm", daemon=True)
    thread.start()
