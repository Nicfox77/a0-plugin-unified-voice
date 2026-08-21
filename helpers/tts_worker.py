"""
Unified PocketTTS Worker Singleton for the unified_voice plugin.

Spawns a long-lived worker subprocess (running in the pocket-tts-venv
which has torch + pocket_tts) and communicates over line-delimited JSON
on stdin/stdout. The main Agent Zero process does NOT have pocket_tts
installed, so all model interaction happens in the worker.

The worker script is reused as-is:
    <plugin>/worker/pocket_tts_worker.py  (bundled code, resolved by helpers/paths.py)

This is the SINGLE shared worker instance for all paths:
  - Telegram streaming TTS
  - Voice gateway live calls (future import)
  - One-shot batch synthesis

Config is read from THIS plugin's config.json (unified_voice), not from the
voice gateway or kokoro configs.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Generator

# ------------------------------------------------------------------ #
#  Config loading                                                     #
# ------------------------------------------------------------------ #

PLUGIN_NAME = "unified_voice"

def _load_config() -> dict[str, Any]:
    """Load config from this plugin's config.json."""
    try:
        from helpers import plugins
        return plugins.get_plugin_config(PLUGIN_NAME) or {}
    except Exception:
        return {}


# ------------------------------------------------------------------ #
#  Worker subprocess manager                                          #
# ------------------------------------------------------------------ #

class _PocketWorker:
    """Manages a single long-lived PocketTTS worker subprocess."""

    def __init__(self, config: dict[str, Any]):
        from usr.plugins.unified_voice.helpers.paths import PLUGIN_ROOT, VENV_PYTHON, VOICES_DIR
        self._venv_python = str(
            config.get("tts_venv_python") or str(VENV_PYTHON)
        ).strip()
        self._worker_script = str(
            config.get("tts_worker_script") or str(PLUGIN_ROOT / "worker" / "pocket_tts_worker.py")
        ).strip()
        self._voice_path = str(
            config.get("tts_voice_path") or str(VOICES_DIR / "rin-clone-2.safetensors")
        ).strip()
        self._quantize = bool(config.get("tts_quantize", True))
        self._temp = float(config.get("tts_temp", 0.8))
        self._eos = float(config.get("tts_eos_threshold", -4.0))
        self._lsd = int(config.get("tts_lsd_decode_steps", 1))
        self._timeout = float(config.get("tts_request_timeout_s", 120.0))

        if not Path(self._venv_python).exists():
            raise FileNotFoundError(f"PocketTTS venv python not found: {self._venv_python}")
        if not Path(self._worker_script).exists():
            raise FileNotFoundError(f"PocketTTS worker script not found: {self._worker_script}")

        self._env = os.environ.copy()
        self._env["POCKET_TTS_VOICE"] = self._voice_path
        self._env["POCKET_TTS_QUANTIZE"] = "1" if self._quantize else "0"
        self._env["POCKET_TTS_TEMP"] = str(self._temp)
        self._env["POCKET_TTS_EOS"] = str(self._eos)
        self._env["POCKET_TTS_LSD"] = str(self._lsd)
        self._env["CUDA_VISIBLE_DEVICES"] = ""

        self._proc: subprocess.Popen | None = None
        self._stderr_tail = ""
        self._out_buf = b""
        self._buf_lock = threading.Lock()
        self._lock = threading.RLock()
        self._next_id = 0
        self._sample_rate = 24000
        self._voice_path_actual = self._voice_path

        self._spawn()

    # ----- lifecycle -----
    def _spawn(self) -> None:
        from helpers.print_style import PrintStyle
        PrintStyle.info(
            f"unified_voice: spawning PocketTTS worker "
            f"(voice={self._voice_path}, quantize={self._quantize}, "
            f"temp={self._temp}, eos={self._eos}, lsd={self._lsd})"
        )
        self._proc = subprocess.Popen(
            [self._venv_python, "-u", self._worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=-1,
            env=self._env,
        )
        threading.Thread(target=self._drain_stderr, name="rin-tts-stderr", daemon=True).start()
        threading.Thread(target=self._reader_main, name="rin-tts-stdout", daemon=True).start()

        ready_msg = self._read_until_id("ready", timeout=180.0)
        if ready_msg is None:
            self._kill()
            raise RuntimeError(
                f"PocketTTS worker failed to become ready within 180s "
                f"(stderr tail: {self._stderr_tail[-500:]!r})"
            )
        self._sample_rate = int(ready_msg.get("sample_rate") or 24000)
        self._voice_path_actual = str(ready_msg.get("voice") or self._voice_path)
        PrintStyle.info(
            f"unified_voice: PocketTTS worker ready "
            f"(voice={self._voice_path_actual}, sample_rate={self._sample_rate})"
        )

    def _kill(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.kill()
            except Exception:
                pass

    def shutdown(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._send({"id": "shutdown"})
                except Exception:
                    pass
                try:
                    self._proc.wait(timeout=3.0)
                except Exception:
                    self._kill()

    def restart(self) -> None:
        """Kill and respawn the worker (e.g. after config change)."""
        with self._lock:
            self._kill()
            self._proc = None
            self._out_buf = b""
            self._stderr_tail = ""
            self._spawn()

    # ----- IO helpers -----
    def _drain_stderr(self) -> None:
        try:
            assert self._proc is not None and self._proc.stderr is not None
            for line in self._proc.stderr:
                self._stderr_tail += line
                if len(self._stderr_tail) > 8000:
                    self._stderr_tail = self._stderr_tail[-8000:]
        except Exception:
            pass

    def _reader_main(self) -> None:
        try:
            assert self._proc is not None and self._proc.stdout is not None
            stream = self._proc.stdout
            while True:
                chunk = stream.read1(4096)
                if chunk == b"":
                    return
                with self._buf_lock:
                    self._out_buf += chunk
        except Exception:
            return

    def _read_line(self, timeout: float) -> str | None:
        deadline = time.time() + timeout
        while True:
            with self._buf_lock:
                if b"\n" in self._out_buf:
                    line, _, self._out_buf = self._out_buf.partition(b"\n")
                    try:
                        return line.decode("utf-8")
                    except UnicodeDecodeError:
                        return None
                buf_empty = not self._out_buf
            if time.time() >= deadline:
                return None
            if self._proc and self._proc.poll() is not None and buf_empty:
                return None
            time.sleep(0.01)

    def _read_until_id(self, target_id: str, timeout: float) -> dict | None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self._read_line(timeout=max(0.1, deadline - time.time()))
            if line is None:
                return None
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if msg.get("id") == target_id:
                return msg
        return None

    def _send(self, msg: dict) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        data = (json.dumps(msg) + "\n").encode("utf-8")
        self._proc.stdin.write(data)
        self._proc.stdin.flush()

    # ----- request/response -----
    def _next_request_id(self) -> str:
        self._next_id += 1
        return f"r{self._next_id}"

    def _request(self, payload: dict[str, Any], timeout: float | None = None) -> dict:
        with self._lock:
            req_id = self._next_request_id()
            payload = {"id": req_id, **payload}
            self._send(payload)

            deadline = time.time() + (timeout or self._timeout)
            while time.time() < deadline:
                line = self._read_line(timeout=max(0.05, deadline - time.time()))
                if line is None:
                    break
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                if msg.get("id") != req_id:
                    continue
                return msg
            raise RuntimeError(
                f"PocketTTS worker did not respond in {self._timeout}s "
                f"(stderr tail: {self._stderr_tail[-500:]!r})"
            )

    # ----- public API -----
    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def voice_path(self) -> str:
        return self._voice_path_actual

    def synthesize(self, text: str, voice: str | None = None) -> tuple[bytes, int]:
        """Non-streaming batch synthesis. Returns (pcm_int16_bytes, sample_rate)."""
        if not text or not text.strip():
            return b"", self._sample_rate
        try:
            resp = self._request({
                "op": "synth",
                "text": text,
                "voice": voice,
                "stream": False,
            })
        except RuntimeError:
            self._kill()
            self._spawn()
            raise
        if not resp.get("ok"):
            raise RuntimeError(f"PocketTTS worker error: {resp.get('error')!r}")
        audio_b64 = resp.get("audio_b64", "")
        pcm = base64.b64decode(audio_b64) if audio_b64 else b""
        return pcm, int(resp.get("sample_rate") or self._sample_rate)

    def synthesize_stream(self, text: str, voice: str | None = None) -> Generator[tuple[bytes, int, int, float], None, None]:
        """Streaming synthesis. Yields (pcm_bytes, sample_rate, num_samples, elapsed_s) tuples.

        The worker emits multiple 'stream' messages followed by an 'end' message.
        """
        if not text or not text.strip():
            return

        with self._lock:
            req_id = self._next_request_id()
            self._send({
                "id": req_id,
                "op": "synth",
                "text": text,
                "voice": voice,
                "stream": True,
            })

            deadline = time.time() + self._timeout
            while time.time() < deadline:
                line = self._read_line(timeout=max(0.05, deadline - time.time()))
                if line is None:
                    break
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                if msg.get("id") != req_id:
                    continue

                op = msg.get("op")
                if op == "stream" and msg.get("ok"):
                    audio_b64 = msg.get("audio_b64", "")
                    pcm = base64.b64decode(audio_b64) if audio_b64 else b""
                    sr = int(msg.get("sample_rate") or self._sample_rate)
                    samples = int(msg.get("samples") or 0)
                    elapsed = float(msg.get("elapsed_s") or 0.0)
                    yield pcm, sr, samples, elapsed
                elif op == "end" and msg.get("ok"):
                    return
                elif not msg.get("ok"):
                    raise RuntimeError(f"PocketTTS stream error: {msg.get('error')!r}")

    def clone_voice(self, wav_path: str, dest_path: str) -> dict:
        """Clone a voice from a WAV file."""
        resp = self._request({
            "op": "clone_voice",
            "wav_path": wav_path,
            "dest_path": dest_path,
        })
        if not resp.get("ok"):
            raise RuntimeError(f"Voice clone failed: {resp.get('error')!r}")
        return resp

    def reload_voice(self, voice_path: str) -> None:
        """Reload the worker with a different voice."""
        resp = self._request({"op": "reload_voice", "voice": voice_path})
        if not resp.get("ok"):
            raise RuntimeError(f"Voice reload failed: {resp.get('error')!r}")
        self._voice_path_actual = voice_path


# ------------------------------------------------------------------ #
#  Module-level singleton                                             #
# ------------------------------------------------------------------ #

_worker: _PocketWorker | None = None
_worker_lock = threading.RLock()

def get_worker(config: dict[str, Any] | None = None) -> _PocketWorker:
    """Get or create the singleton PocketTTS worker."""
    global _worker
    with _worker_lock:
        if _worker is not None:
            return _worker
        cfg = config or _load_config()
        try:
            from usr.plugins.unified_voice.helpers import voice_library

            active_voice = voice_library.get_active_voice_path(cfg)
            if active_voice:
                cfg = {**cfg, "tts_voice_path": active_voice}
        except Exception:
            pass
        _worker = _PocketWorker(cfg)
        return _worker

def shutdown_worker() -> None:
    """Gracefully shut down the singleton worker."""
    global _worker
    with _worker_lock:
        if _worker is not None:
            _worker.shutdown()
            _worker = None

def restart_worker() -> None:
    """Restart the worker (e.g. after config change)."""
    global _worker
    with _worker_lock:
        if _worker is not None:
            _worker.restart()
        else:
            cfg = _load_config()
            _worker = _PocketWorker(cfg)

# ------------------------------------------------------------------ #
#  High-level convenience API (for voice gateway import)              #
# ------------------------------------------------------------------ #

def _effective_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        from usr.plugins.unified_voice.helpers import runtime_config

        return runtime_config.get_config(include_secrets=True) if config is None else runtime_config.normalize_config(config)
    except Exception:
        return config or _load_config()


def _provider_backend(config: dict[str, Any] | None = None):
    cfg = _effective_config(config)

    def _pocket_synthesize(text: str, voice: str | None = None) -> tuple[bytes, int]:
        return get_worker(cfg).synthesize(text, voice=voice)

    def _pocket_stream(text: str, voice: str | None = None):
        yield from get_worker(cfg).synthesize_stream(text, voice=voice)

    from usr.plugins.unified_voice.helpers.tts_providers import get_tts_backend

    return get_tts_backend(cfg, _pocket_synthesize, _pocket_stream)


def synthesize(
    text: str,
    voice: str | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[bytes, int]:
    """Synthesize text to PCM int16 bytes. Returns (pcm, sample_rate)."""
    return _provider_backend(config).synthesize(text, voice=voice)

def synthesize_stream(
    text: str,
    voice: str | None = None,
    config: dict[str, Any] | None = None,
):
    """Stream synthesis. Yields (pcm_bytes, sample_rate, num_samples, elapsed_s)."""
    yield from _provider_backend(config).synthesize_stream(text, voice=voice)

async def synthesize_async(
    text: str,
    voice: str | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[bytes, int]:
    """Async wrapper for synthesize()."""
    return await asyncio.to_thread(synthesize, text, voice, config)
