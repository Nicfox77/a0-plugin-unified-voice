"""Persistent transcribe-cpp Parakeet worker shared by every voice path."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from usr.plugins.unified_voice.helpers.paths import PARAKEET_GGUF_PATH, PARAKEET_WORKER_BIN


class ParakeetWorker:
    """One loaded model and one serialized active stream."""

    def __init__(self, config: dict[str, Any]):
        self.model_path = Path(config.get("stt_model_path") or PARAKEET_GGUF_PATH)
        self.binary = Path(config.get("stt_worker_binary") or PARAKEET_WORKER_BIN)
        self.threads = int(config.get("stt_threads") or 0)
        self.timeout = float(config.get("stt_request_timeout_s") or 120.0)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.RLock()
        self._stream_lock = threading.Lock()
        self._next_id = 0
        self.info: dict[str, Any] = {}
        self._spawn()

    def _spawn(self) -> None:
        if not self.binary.is_file():
            raise FileNotFoundError(f"Parakeet worker binary not found: {self.binary}")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Parakeet GGUF model not found: {self.model_path}")
        env = os.environ.copy()
        env["PARAKEET_MODEL_PATH"] = str(self.model_path)
        env["PARAKEET_THREADS"] = str(self.threads)
        self._proc = subprocess.Popen(
            [str(self.binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
        )
        threading.Thread(target=self._drain_stderr, daemon=True, name="rin-stt-stderr").start()
        ready = self._read(180.0)
        if not ready or ready.get("id") != "ready" or not ready.get("ok"):
            self.shutdown(force=True)
            raise RuntimeError(f"Parakeet worker failed to start: {ready}")
        self.info = ready

    def _drain_stderr(self) -> None:
        try:
            assert self._proc and self._proc.stderr
            for _line in self._proc.stderr:
                pass
        except Exception:
            pass

    def _read(self, timeout: float) -> dict[str, Any] | None:
        assert self._proc and self._proc.stdout
        # The native worker responds once per command. poll() protects against
        # silent death; normal inference is bounded by the service timeout.
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                return None
            import select
            ready, _, _ = select.select([self._proc.stdout], [], [], min(0.1, deadline - time.monotonic()))
            if ready:
                line = self._proc.stdout.readline()
                return json.loads(line) if line else None
        return None

    def _request(self, op: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            assert self._proc and self._proc.stdin
            self._next_id += 1
            req_id = f"s{self._next_id}"
            self._proc.stdin.write(json.dumps({"id": req_id, "op": op, **payload}) + "\n")
            self._proc.stdin.flush()
            response = self._read(self.timeout)
            if not response or response.get("id") != req_id:
                raise RuntimeError(f"Parakeet worker timed out during {op}")
            if not response.get("ok"):
                raise RuntimeError(str(response.get("error") or f"Parakeet {op} failed"))
            return response

    def create_stream(self) -> "ParakeetStream":
        self._stream_lock.acquire()
        try:
            self._request("start")
            return ParakeetStream(self)
        except Exception:
            self._stream_lock.release()
            raise

    def shutdown(self, force: bool = False) -> None:
        proc = self._proc
        if not proc or proc.poll() is not None:
            return
        if not force:
            try: self._request("shutdown")
            except Exception: pass
        if proc.poll() is None:
            proc.kill()


class ParakeetStream:
    def __init__(self, worker: ParakeetWorker):
        self.worker = worker
        self.closed = False
        self.last_text = ""

    def feed(self, samples: np.ndarray) -> str:
        if self.closed:
            return self.last_text
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        pcm = np.clip(audio * 32768.0, -32768, 32767).astype("<i2").tobytes()
        response = self.worker._request("feed", audio_b64=base64.b64encode(pcm).decode("ascii"))
        self.last_text = str(response.get("display") or response.get("full") or self.last_text)
        return self.last_text

    def endpoint_reached(self) -> bool:
        return False

    def finalize(self) -> str:
        if self.closed:
            return self.last_text
        try:
            response = self.worker._request("finish")
            self.last_text = str(response.get("display") or response.get("full") or self.last_text)
            return self.last_text
        finally:
            self.close(release_only=True)

    def close(self, release_only: bool = False) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if not release_only:
                self.worker._request("cancel")
        finally:
            self.worker._stream_lock.release()


_singleton_lock = threading.RLock()
_singleton: ParakeetWorker | None = None


def get_worker(config: dict[str, Any]) -> ParakeetWorker:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = ParakeetWorker(config)
        return _singleton
