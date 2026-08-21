from __future__ import annotations

import base64
import io
import logging
import re
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

from usr.plugins.unified_voice.helpers.paths import LEGACY_VOICES_DIR, VOICES_DIR

logger = logging.getLogger("unified_voice.voice_library")

VOICE_EXTENSIONS = (".safetensors", ".wav")


def safe_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "").strip())
    safe = safe.strip("._")
    return safe or "voice"


def voice_dir() -> Path:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    migrate_legacy_voices()
    return VOICES_DIR


def migrate_legacy_voices() -> list[str]:
    """Copy legacy voice_gateway voices into the unified_voice data dir.

    The old files are left in place. This keeps rollback easy while making
    unified_voice the active owner from now on.
    """
    copied: list[str] = []
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    if not LEGACY_VOICES_DIR.is_dir():
        return copied
    for ext in VOICE_EXTENSIONS:
        for source in sorted(LEGACY_VOICES_DIR.glob(f"*{ext}")):
            if not source.is_file():
                continue
            dest = VOICES_DIR / source.name
            if dest.exists():
                continue
            try:
                dest.write_bytes(source.read_bytes())
                copied.append(str(dest))
            except Exception as exc:
                logger.warning("Could not migrate voice %s: %s", source, exc)
    return copied


def _load_rin_config() -> dict[str, Any]:
    try:
        from helpers import plugins

        return plugins.get_plugin_config("unified_voice") or {}
    except Exception:
        return {}


def _persist_default_voice(path: Path) -> None:
    try:
        from helpers import plugins

        current = plugins.get_plugin_config("unified_voice") or {}
        current["tts_voice_path"] = str(path.resolve())
        plugins.save_plugin_config(
            plugin_name="unified_voice",
            project_name="",
            agent_profile="",
            settings=current,
        )
    except Exception as exc:
        logger.warning("Could not persist default voice %s: %s", path, exc)


def _legacy_to_managed(path: Path) -> Path:
    try:
        rel = path.resolve().relative_to(LEGACY_VOICES_DIR.resolve())
    except Exception:
        return path
    candidate = VOICES_DIR / rel
    return candidate if candidate.exists() else path


def _voice_files() -> list[Path]:
    vdir = voice_dir()
    files: list[Path] = []
    seen: set[str] = set()
    for ext in VOICE_EXTENSIONS:
        for path in sorted(vdir.glob(f"*{ext}")):
            if path.stem in seen:
                continue
            seen.add(path.stem)
            files.append(path)
    return files


def _candidate_paths(config: dict[str, Any] | None = None) -> list[Path]:
    cfg = config or {}
    rin_cfg = _load_rin_config()
    candidates: list[Path] = []
    for value in (
        cfg.get("tts_voice_path") if isinstance(cfg, dict) else "",
        rin_cfg.get("tts_voice_path") if isinstance(rin_cfg, dict) else "",
    ):
        text = str(value or "").strip()
        if text:
            candidates.append(_legacy_to_managed(Path(text).expanduser()))

    preferred = VOICES_DIR / "rin-clone-2.safetensors"
    if preferred.exists():
        candidates.append(preferred)
    candidates.extend(_voice_files())
    return candidates


def get_active_voice_path(config: dict[str, Any] | None = None) -> str:
    for candidate in _candidate_paths(config):
        try:
            if candidate.exists():
                return str(candidate.resolve())
        except Exception:
            continue
    first = _voice_files()
    return str(first[0].resolve()) if first else ""


def resolve_voice_path(
    *,
    voice_path: str = "",
    name: str = "",
    config: dict[str, Any] | None = None,
) -> Path:
    vdir = voice_dir().resolve()
    target: Path | None = None
    if voice_path:
        target = _legacy_to_managed(Path(voice_path).expanduser())
    elif name:
        safe = safe_name(name)
        for ext in VOICE_EXTENSIONS:
            candidate = vdir / f"{safe}{ext}"
            if candidate.exists():
                target = candidate
                break
    else:
        active = get_active_voice_path(config)
        if active:
            target = Path(active)

    if target is None:
        raise FileNotFoundError("No voice selected")
    if not target.exists():
        raise FileNotFoundError(f"Voice file not found: {target}")
    try:
        target.resolve().relative_to(vdir)
    except ValueError as exc:
        raise ValueError(f"Voice must live under {vdir}") from exc
    return target.resolve()


def list_voices_detailed(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    active = get_active_voice_path(config)
    active_resolved = str(Path(active).resolve()) if active else ""
    out: list[dict[str, Any]] = []
    for path in _voice_files():
        try:
            stat = path.stat()
            modified = time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))
            size = stat.st_size
        except Exception:
            modified = ""
            size = 0
        resolved = str(path.resolve())
        out.append(
            {
                "name": path.stem,
                "path": resolved,
                "type": "safetensors" if path.suffix == ".safetensors" else "wav",
                "size_bytes": size,
                "modified": modified,
                "is_active": resolved == active_resolved,
            }
        )
    return out


def build_payload(config: dict[str, Any] | None = None) -> dict[str, Any]:
    voices = list_voices_detailed(config)
    active = get_active_voice_path(config)
    return {
        "ok": True,
        "voices": voices,
        "active_voice": active or None,
        "voice_dir": str(voice_dir()),
        "legacy_voice_dir": str(LEGACY_VOICES_DIR),
    }


def set_default_voice(
    *,
    voice_path: str = "",
    name: str = "",
    config: dict[str, Any] | None = None,
    reload_worker: bool = False,
) -> dict[str, Any]:
    target = resolve_voice_path(voice_path=voice_path, name=name, config=config)
    _persist_default_voice(target)
    if reload_worker:
        try:
            from usr.plugins.unified_voice.helpers import tts_worker

            worker = getattr(tts_worker, "_worker", None)
            if worker is not None:
                worker.reload_voice(str(target))
        except Exception as exc:
            logger.warning("Could not hot-reload PocketTTS voice %s: %s", target, exc)
    payload = build_payload(config)
    payload["voice_path"] = str(target)
    return payload


def delete_voice(
    *,
    name: str,
    allow_active: bool = False,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    safe = safe_name(name)
    vdir = voice_dir()
    active = get_active_voice_path(config)
    active_path = Path(active).resolve() if active else None
    removed = False
    removed_active = False
    for ext in VOICE_EXTENSIONS:
        target = vdir / f"{safe}{ext}"
        if not (target.exists() or target.is_symlink()):
            continue
        is_active = bool(active_path and target.resolve() == active_path)
        if is_active and not allow_active:
            raise ValueError("Cannot delete the active default voice without allow_active")
        if target.is_symlink() or target.is_file():
            target.unlink()
            removed = True
            removed_active = removed_active or is_active

    if not removed:
        raise FileNotFoundError(f"Voice '{safe}' not found")

    promoted = ""
    if removed_active:
        remaining = _voice_files()
        if remaining:
            promoted = str(remaining[0].resolve())
            _persist_default_voice(remaining[0])

    payload = build_payload(config)
    payload.update({"removed": safe, "promoted_default": promoted or None})
    return payload


def decode_wav(wav_bytes: bytes) -> tuple[int, bytes]:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getnchannels() != 1:
                raise ValueError("WAV must be mono")
            if wf.getsampwidth() != 2:
                raise ValueError("WAV must be 16-bit PCM")
            rate = wf.getframerate()
            pcm = wf.readframes(wf.getnframes())
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid WAV: {exc}") from exc
    return rate, pcm


def clone_voice_from_wav(
    *,
    name: str,
    wav_path: str,
    label: str = "",
    overwrite: bool = False,
    set_default: bool = True,
) -> dict[str, Any]:
    safe = safe_name(name)
    source = Path(wav_path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"wav not found: {wav_path}")

    dest = voice_dir() / f"{safe}.safetensors"
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Voice '{safe}' already exists")

    from usr.plugins.unified_voice.helpers import tts_worker

    started = time.time()
    worker = tts_worker.get_worker()
    result = worker.clone_voice(str(source), str(dest))
    elapsed = round(time.time() - started, 3)
    size = dest.stat().st_size if dest.exists() else int(result.get("size_bytes") or 0)
    if set_default:
        _persist_default_voice(dest)
        try:
            worker.reload_voice(str(dest))
        except Exception as exc:
            logger.warning("Could not hot-reload cloned voice %s: %s", dest, exc)
    payload = build_payload()
    payload["voice"] = {
        "name": safe,
        "path": str(dest.resolve()),
        "type": "safetensors",
        "size_bytes": size,
        "elapsed_s": elapsed,
        "label": label,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
    }
    return payload


def clone_voice_from_upload(
    *,
    name: str,
    wav_base64: str,
    label: str = "browser",
    overwrite: bool = False,
    set_default: bool = True,
) -> dict[str, Any]:
    if not wav_base64:
        raise ValueError("Missing wav_base64")
    try:
        wav_bytes = base64.b64decode(wav_base64, validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64: {exc}") from exc
    rate, pcm = decode_wav(wav_bytes)
    if len(pcm) < 2 * rate * 2:
        raise ValueError(
            f"Recording too short: {len(pcm) / (2 * rate):.1f}s; need at least 2.0s"
        )

    tmp_dir = Path(tempfile.gettempdir()) / "rin_voice_clones"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        suffix=".wav", prefix="clone_", dir=tmp_dir, delete=False
    )
    try:
        tmp.write(wav_bytes)
        tmp_path = tmp.name
    finally:
        tmp.close()

    try:
        payload = clone_voice_from_wav(
            name=name,
            wav_path=tmp_path,
            label=label,
            overwrite=overwrite,
            set_default=set_default,
        )
        payload["voice"]["sample_rate"] = rate
        return payload
    finally:
        try:
            Path(tmp_path).unlink()
        except Exception:
            pass


def synthesize_preview(
    *,
    text: str,
    voice_path: str = "",
    name: str = "",
) -> dict[str, Any]:
    text = str(text or "").strip()
    if not text:
        return {"ok": True, "audio": "", "sample_rate": 24000, "text": ""}

    from usr.plugins.unified_voice.helpers import runtime_config, tts_worker

    cfg = runtime_config.get_config(include_secrets=True)
    resolved_voice = ""
    if str(cfg.get("tts_engine") or "pocket_tts").strip().lower() == "pocket_tts":
        resolved_voice = str(
            resolve_voice_path(voice_path=voice_path, name=name, config=cfg)
        )
    pcm, sample_rate = tts_worker.synthesize(
        text,
        voice=resolved_voice or None,
        config=cfg,
    )
    if not pcm:
        return {"ok": True, "audio": "", "sample_rate": sample_rate, "text": text}

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm)
    return {
        "ok": True,
        "audio": base64.b64encode(buf.getvalue()).decode("ascii"),
        "sample_rate": int(sample_rate),
        "text": text,
        "mime_type": "audio/wav",
        "voice_path": resolved_voice or None,
    }
