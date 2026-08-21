"""
TTS runtime shim for the voice_gateway plugin.

All TTS model settings and worker lifecycle now live in the unified_voice
plugin (which is the source of truth for the unified PocketTTS worker).
This shim preserves the public API the rest of voice_gateway expects
(``synthesize_to_pcm16``, ``synthesize_stream``, ``list_voices``,
``list_voices_detailed``, ``resolve_voice``, ``clone_voice``,
``reload_default_voice``, ``prewarm``, ``is_default_valid``,
``synthesize_to_wav_base64``, ``shutdown``) but delegates synthesis,
voice cloning, and worker reload to ``unified_voice.helpers.tts_worker``.

Voice-list / resolve-voice operations are delegated to
``unified_voice.helpers.voice_library``. The voice gateway keeps this shim
only for back-compat with existing call code and routes.

Public API:
    resolve_engine(config) -> "pocket_tts"   (kept for back-compat)
    get_runtime(config) -> this module
    list_voices(config) -> list[str]
    list_voices_detailed(config) -> list[dict]
    resolve_voice(config) -> str  (absolute path)
    prewarm(config) -> None
    is_default_valid(config) -> bool
    synthesize_to_pcm16(text, config) -> (pcm_bytes, sample_rate, prepared_text)
    synthesize_stream(text, config) -> Iterator[(pcm, sr, samples, elapsed)]
    synthesize_to_wav_base64(text, config) -> dict
    clone_voice(wav_path, dest_path, config, label) -> dict
    reload_default_voice(voice_path, config) -> None
    shutdown() -> None
"""
from __future__ import annotations

import base64
import importlib.util
import io
import sys
import time
import wave
from pathlib import Path
from typing import Any

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
_RIN_VOICE_ROOT = PLUGIN_ROOT.parent / "unified_voice"
from usr.plugins.unified_voice.helpers.paths import VOICES_DIR
_VOICE_DIR_DEFAULT = VOICES_DIR
_VOICE_DIR_NAME = "voices"

# Recognized voice file extensions. PocketTTS uses .safetensors for
# cloned voices; .wav is also accepted for parity with the old runtime.
_VOICE_EXTENSIONS = (".safetensors", ".wav")


def _load_helper(name: str):
    """Load a voice_gateway helper module via importlib (Agent Zero's
    plugin-loader pattern)."""
    module_name = f"voice_gateway_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    module_path = PLUGIN_ROOT / "helpers" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load voice_gateway helper: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_rin_tts_worker():
    """Load the unified_voice.helpers.tts_worker module.

    This is the SINGLE shared PocketTTS worker for the whole Agent Zero
    deployment (Telegram streaming, voice-gateway live calls, etc.).
    """
    module_name = "rin_voice_tts_worker"
    if module_name in sys.modules:
        return sys.modules[module_name]
    module_path = _RIN_VOICE_ROOT / "helpers" / "tts_worker.py"
    if not module_path.exists():
        raise ImportError(
            f"Could not find unified_voice TTS worker: {module_path}. "
            "The unified_voice plugin must be installed and enabled."
        )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load unified_voice TTS worker: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_rin_voice_library():
    from usr.plugins.unified_voice.helpers import voice_library

    return voice_library


# Cached worker module — the underlying _PocketWorker singleton inside it
# is itself a module-level singleton, so calling get_worker() from
# multiple call sites in voice_gateway returns the same process.
_tts_worker = None
_tts_worker_lock_attr = "_voice_gateway_tts_worker_lock"


def _get_tts_worker():
    """Lazily load the unified_voice TTS worker module."""
    global _tts_worker
    if _tts_worker is None:
        _tts_worker = _load_rin_tts_worker()
    return _tts_worker


def _load_rin_config() -> dict[str, Any]:
    """Load the unified_voice plugin config (source of truth for TTS)."""
    try:
        from usr.plugins.unified_voice.helpers import runtime_config

        return runtime_config.get_config()
    except Exception:
        try:
            from helpers import plugins
            return plugins.get_plugin_config("unified_voice") or {}
        except Exception:
            return {}


def _rin_tts_engine(config: dict[str, Any] | None = None) -> str:
    rin_cfg = _load_rin_config()
    return str(rin_cfg.get("tts_engine") or "pocket_tts").strip().lower()


def _get_active_voice_path(config: dict[str, Any] | None = None) -> str:
    return _load_rin_voice_library().get_active_voice_path(config)


def _voice_dir(config: dict[str, Any] | None = None) -> Path:
    return _load_rin_voice_library().voice_dir()


# ------------------------------------------------------------------ #
#  Public API — mirrors the old tts_runtime surface                  #
# ------------------------------------------------------------------ #

def resolve_engine(config: dict[str, Any] | None = None) -> str:
    del config
    return str(_load_rin_config().get("tts_provider") or "pocket_tts")


def get_runtime(config: dict[str, Any] | None = None):
    """Return ``self`` for back-compat (the old API returned the
    pocket_tts_runtime module object)."""
    return sys.modules[__name__]


def list_voices(config: dict[str, Any] | None = None) -> list[str]:
    """Return the list of voice file names (no extension) available
    in the voice directory."""
    return [item["name"] for item in list_voices_detailed(config)]


def list_voices_detailed(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return the list of voices as dicts with name, path, type, size."""
    return _load_rin_voice_library().list_voices_detailed(config)


def resolve_voice(config: dict[str, Any] | None = None) -> str:
    """Return the absolute path of the active default voice."""
    path = _load_rin_voice_library().get_active_voice_path(config)
    if not path:
        raise FileNotFoundError(
            f"No voice files found in {_VOICE_DIR_DEFAULT}. "
            "Record a new voice via the enrollment flow."
        )
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Active voice path does not exist: {path}"
        )
    return str(Path(path).resolve())


def prewarm(config: dict[str, Any] | None = None) -> None:
    """Spawn the singleton PocketTTS worker (loads the model into RAM
    and waits for ``ready``). Safe to call multiple times — the worker
    is a process-wide singleton."""
    if resolve_engine(config) != "pocket_tts":
        return
    try:
        worker = _get_tts_worker()
        worker.get_worker()
    except Exception:
        # Prewarm is best-effort; if the model can't be loaded right
        # now the next synthesize() call will retry. Don't crash the
        # caller (e.g. WS prewarm_engines).
        from helpers.print_style import PrintStyle
        PrintStyle.warning(
            f"voice_gateway: PocketTTS prewarm failed "
            f"(will retry on first synthesize): "
            f"{__import__('traceback').format_exc(limit=2)}"
        )


def is_default_valid(config: dict[str, Any] | None = None) -> bool:
    """True if the configured default voice file is present on disk."""
    try:
        path = _get_active_voice_path(config)
    except Exception:
        return False
    return bool(path) and Path(path).exists()


def _prepare_text(text: str, config: dict[str, Any] | None) -> str:
    """Apply the same optional text preparation the old tts_runtime did
    (strip markdown / normalize for speech) so the public behavior is
    preserved. We intentionally keep this lightweight — the heavy lifting
    lives in the unified_voice worker."""
    if not text:
        return ""
    cfg = config or {}
    tts_cfg = cfg.get("tts", {}) if isinstance(cfg, dict) else {}
    # Read normalization settings from unified_voice (the authoritative TTS
    # config), falling back to the gateway's own legacy keys.
    rin_cfg = _load_rin_config()
    strip = rin_cfg.get("tts_strip_markdown", tts_cfg.get("strip_markdown", True))
    normalize = rin_cfg.get("tts_normalize_text", tts_cfg.get("normalize_text", True))
    if strip:
        try:
            text_proc = _load_helper("text_processing")
            if hasattr(text_proc, "strip_markdown"):
                text = text_proc.strip_markdown(text)
        except Exception:
            pass
    if normalize:
        try:
            text_proc = _load_helper("text_processing")
            if hasattr(text_proc, "normalize_for_speech"):
                text = text_proc.normalize_for_speech(text)
        except Exception:
            pass
    return (text or "").strip()


def synthesize_to_pcm16(
    text: str, config: dict[str, Any] | None = None
) -> tuple[bytes, int, str]:
    """Synthesize text to int16 PCM bytes. Returns (pcm, sample_rate, prepared_text)."""
    prepared = _prepare_text(text, config)
    if not prepared:
        return b"", 24000, ""
    voice_arg: str | None = None
    provider = resolve_engine(config)
    if provider == "pocket_tts":
        try:
            voice_arg = resolve_voice(config)
        except FileNotFoundError:
            voice_arg = None
    if provider == "pocket_tts":
        worker = _get_tts_worker()
        pcm, sample_rate = worker.synthesize(prepared, voice=voice_arg, config=_load_rin_config())
    else:
        from usr.plugins.unified_voice.helpers.tts_providers import get_tts_backend
        backend = get_tts_backend(_load_rin_config())
        pcm, sample_rate = backend.synthesize(prepared, voice=voice_arg)
    return pcm, int(sample_rate), prepared


def synthesize_stream(text: str, config: dict[str, Any] | None = None):
    """Streaming synthesis. Yields (pcm_bytes, sample_rate, num_samples, elapsed_s)
    tuples. The first audio chunk reaches the caller as soon as the
    worker emits a ``stream`` message — typically well under a second
    from the moment the LLM finishes a sentence."""
    prepared = _prepare_text(text, config)
    if not prepared:
        return
    voice_arg: str | None = None
    provider = resolve_engine(config)
    if provider == "pocket_tts":
        try:
            voice_arg = resolve_voice(config)
        except FileNotFoundError:
            voice_arg = None
    if provider == "pocket_tts":
        worker = _get_tts_worker()
        yield from worker.synthesize_stream(prepared, voice=voice_arg, config=_load_rin_config())
    else:
        from usr.plugins.unified_voice.helpers.tts_providers import get_tts_backend
        backend = get_tts_backend(_load_rin_config())
        yield from backend.synthesize_stream(prepared, voice=voice_arg)


def synthesize_to_wav_base64(
    text: str, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Synthesize text and return a base64-encoded WAV for browser preview."""
    prepared = _prepare_text(text, config)
    if not prepared:
        return {"audio": "", "sample_rate": 24000, "text": ""}

    pcm, sample_rate, _ = synthesize_to_pcm16(prepared, config)
    if not pcm:
        return {"audio": "", "sample_rate": sample_rate, "text": prepared}

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return {
        "audio": base64.b64encode(buf.getvalue()).decode("ascii"),
        "sample_rate": sample_rate,
        "text": prepared,
        "mime_type": "audio/wav",
    }


def clone_voice(
    wav_path: str,
    dest_path: str,
    config: dict[str, Any] | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Clone a voice from a WAV file by delegating to the unified_voice
    PocketTTS worker. The returned dict matches the old shape
    (``size_bytes`` and ``elapsed_s``) so existing callers don't change."""
    start = time.time()
    worker = _get_tts_worker()
    # The worker spawns the PocketTTS model on first synth / clone
    # call (whichever comes first). clone_voice is op = "clone_voice"
    # inside the worker; it requires the model to already be loaded
    # so the worker uses get_worker() to force prewarm if needed.
    worker.get_worker()
    result = worker.get_worker().clone_voice(wav_path, dest_path)
    elapsed = time.time() - start
    try:
        size_bytes = Path(dest_path).stat().st_size
    except Exception:
        size_bytes = 0
    return {
        "ok": True,
        "voice": {
            "name": Path(dest_path).stem,
            "path": str(Path(dest_path).resolve()),
            "type": "safetensors",
            "size_bytes": size_bytes,
            "elapsed_s": round(elapsed, 3),
            "label": label,
        },
        "size_bytes": size_bytes,
        "elapsed_s": round(elapsed, 3),
        "label": label,
    }


def reload_default_voice(
    voice_path: str, config: dict[str, Any] | None = None
) -> None:
    """Hot-reload the singleton PocketTTS worker with a different voice.
    The change persists in unified_voice's tts_voice_path config so future
    worker restarts (e.g. after a deploy) pick up the new voice."""
    worker = _get_tts_worker()
    worker.get_worker().reload_voice(voice_path)
    # Also persist to unified_voice's config so the new default survives
    # worker restarts. We do this best-effort — a failure here only
    # means the next restart will go back to the old default; the live
    # call already works because the worker is hot-reloaded.
    try:
        from helpers import plugins
        current = plugins.get_plugin_config("unified_voice") or {}
        current["tts_voice_path"] = str(Path(voice_path).resolve())
        plugins.save_plugin_config(
            plugin_name="unified_voice",
            project_name="",
            agent_profile="",
            settings=current,
        )
    except Exception as exc:
        from helpers.print_style import PrintStyle
        PrintStyle.warning(
            f"voice_gateway: could not persist new default voice to "
            f"unified_voice config: {exc}"
        )


def shutdown() -> None:
    """Gracefully shut down the singleton PocketTTS worker.

    Note: this shuts down the *shared* worker — other call sites
    (Telegram streaming) will spawn a new one on next use. Mostly
    useful for tests / clean restart scripts.
    """
    try:
        worker = _get_tts_worker()
        worker.shutdown_worker()
    except Exception:
        pass
