"""Offline and streaming HTTP service for Parakeet Unified EN 0.6B."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import json
import logging
import os
import select
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("parakeet-server")

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8004"))
MODEL_PATH = os.environ.get(
    "PARAKEET_MODEL_PATH",
    "/models/parakeet-unified-en-0.6b-Q8_0.gguf",
)
WORKER_PATH = os.environ.get("PARAKEET_WORKER_PATH", "/app/parakeet-worker")
THREADS = max(1, int(os.environ.get("PARAKEET_THREADS", "8")))
BACKEND = os.environ.get("PARAKEET_BACKEND", "auto")
REQUEST_TIMEOUT = max(
    5.0,
    float(os.environ.get("PARAKEET_REQUEST_TIMEOUT_SECONDS", "120")),
)
MAX_AUDIO_SECONDS = max(
    1.0,
    float(os.environ.get("PARAKEET_MAX_AUDIO_SECONDS", "1800")),
)
SAMPLE_RATE = 16000


class ParakeetWorker:
    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.lock = threading.RLock()
        self.stream_lock = threading.Lock()
        self.next_id = 0
        self.info: dict[str, Any] = {}
        self.started_at = time.time()
        self.requests = 0
        self.failures = 0
        self.last_error: str | None = None
        self.warmup_s = 0.0
        self._spawn()
        self._warmup()

    def _spawn(self) -> None:
        environment = os.environ.copy()
        environment.update(
            {
                "PARAKEET_MODEL_PATH": MODEL_PATH,
                "PARAKEET_THREADS": str(THREADS),
                "PARAKEET_BACKEND": BACKEND,
            }
        )
        self.process = subprocess.Popen(
            [WORKER_PATH],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=environment,
        )
        threading.Thread(
            target=self._drain_stderr,
            daemon=True,
            name="parakeet-stderr",
        ).start()
        ready = self._read(180.0)
        if not ready or ready.get("id") != "ready" or not ready.get("ok"):
            self.close(force=True)
            raise RuntimeError(f"Parakeet worker failed to start: {ready}")
        self.info = ready
        log.info("Parakeet worker ready: %s", ready)

    def _warmup(self) -> None:
        seconds = max(
            0.0,
            min(30.0, float(os.environ.get("PARAKEET_WARMUP_SECONDS", "4"))),
        )
        if seconds == 0:
            return
        started = time.perf_counter()
        stream = self.create_stream()
        try:
            remaining = int(seconds * SAMPLE_RATE)
            silence = np.zeros(1600, dtype=np.float32)
            while remaining > 0:
                chunk_size = min(remaining, len(silence))
                stream.feed(silence[:chunk_size])
                remaining -= chunk_size
            stream.finalize()
        except Exception:
            stream.close()
            raise
        self.warmup_s = time.perf_counter() - started
        log.info("Parakeet Vulkan warm-up completed in %.3fs", self.warmup_s)

    def _drain_stderr(self) -> None:
        try:
            assert self.process and self.process.stderr
            for line in self.process.stderr:
                log.info("worker: %s", line.rstrip())
        except Exception:
            log.exception("worker stderr reader failed")

    def _read(self, timeout: float) -> dict[str, Any] | None:
        assert self.process and self.process.stdout
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                return None
            remaining = max(0.0, deadline - time.monotonic())
            readable, _, _ = select.select(
                [self.process.stdout],
                [],
                [],
                min(0.1, remaining),
            )
            if readable:
                line = self.process.stdout.readline()
                return json.loads(line) if line else None
        return None

    def request(self, operation: str, **payload: Any) -> dict[str, Any]:
        with self.lock:
            assert self.process and self.process.stdin
            if self.process.poll() is not None:
                raise RuntimeError("Parakeet worker is not running")
            self.next_id += 1
            request_id = str(self.next_id)
            self.process.stdin.write(
                json.dumps({"id": request_id, "op": operation, **payload}) + "\n"
            )
            self.process.stdin.flush()
            response = self._read(REQUEST_TIMEOUT)
            if not response or response.get("id") != request_id:
                raise TimeoutError(f"Parakeet worker timed out during {operation}")
            if not response.get("ok"):
                raise RuntimeError(
                    str(response.get("error") or f"Parakeet {operation} failed")
                )
            return response

    def create_stream(self) -> "ParakeetStream":
        if not self.stream_lock.acquire(timeout=REQUEST_TIMEOUT):
            raise TimeoutError("another Parakeet stream is still active")
        try:
            self.request("start")
            return ParakeetStream(self)
        except Exception:
            self.stream_lock.release()
            raise

    def close(self, force: bool = False) -> None:
        process = self.process
        if not process or process.poll() is not None:
            return
        if not force:
            try:
                self.request("shutdown")
            except Exception:
                pass
        if process.poll() is None:
            process.kill()


class ParakeetStream:
    def __init__(self, worker: ParakeetWorker) -> None:
        self.worker = worker
        self.closed = False
        self.last_text = ""
        self.input_samples = 0

    def feed(self, audio: np.ndarray) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError("stream is closed")
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if self.input_samples + samples.size > int(MAX_AUDIO_SECONDS * SAMPLE_RATE):
            raise ValueError(f"audio exceeds {MAX_AUDIO_SECONDS:g} second limit")
        self.input_samples += samples.size
        pcm = np.clip(samples * 32768.0, -32768, 32767).astype("<i2").tobytes()
        response = self.worker.request(
            "feed",
            audio_b64=base64.b64encode(pcm).decode("ascii"),
        )
        self.last_text = str(
            response.get("display") or response.get("full") or self.last_text
        )
        return response

    def finalize(self) -> dict[str, Any]:
        if self.closed:
            return {"display": self.last_text, "full": self.last_text, "is_final": True}
        try:
            response = self.worker.request("finish")
            self.last_text = str(
                response.get("display") or response.get("full") or self.last_text
            )
            return response
        finally:
            self.close(release_only=True)

    def close(self, release_only: bool = False) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if not release_only:
                self.worker.request("cancel")
        finally:
            self.worker.stream_lock.release()


worker: ParakeetWorker | None = None
executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="parakeet",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global worker
    loop = asyncio.get_running_loop()
    try:
        worker = await loop.run_in_executor(executor, ParakeetWorker)
    except Exception as exc:
        log.exception("Parakeet startup failed")
        worker = None
        raise RuntimeError(f"Parakeet startup failed: {exc}") from exc
    yield
    if worker:
        worker.close()
    executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Parakeet Unified ASR", version="1.0.0", lifespan=lifespan)


def _decode_wav(data: bytes) -> np.ndarray:
    import io
    import wave

    try:
        with wave.open(io.BytesIO(data), "rb") as audio:
            if audio.getnchannels() != 1:
                raise ValueError("WAV input must be mono")
            if audio.getframerate() != SAMPLE_RATE:
                raise ValueError("WAV input must use a 16000 Hz sample rate")
            if audio.getsampwidth() != 2:
                raise ValueError("WAV input must be signed 16-bit PCM")
            frames = audio.readframes(audio.getnframes())
    except wave.Error as exc:
        raise ValueError(f"invalid PCM WAV: {exc}") from exc
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def _transcribe(audio: np.ndarray) -> dict[str, Any]:
    if worker is None:
        raise RuntimeError("model is not ready")
    if len(audio) > int(MAX_AUDIO_SECONDS * SAMPLE_RATE):
        raise ValueError(f"audio exceeds {MAX_AUDIO_SECONDS:g} second limit")
    started = time.perf_counter()
    stream = worker.create_stream()
    try:
        for position in range(0, len(audio), 1600):
            stream.feed(audio[position : position + 1600])
        result = stream.finalize()
    except Exception:
        stream.close()
        worker.failures += 1
        raise
    worker.requests += 1
    elapsed = time.perf_counter() - started
    duration = len(audio) / SAMPLE_RATE
    return {
        "text": str(result.get("display") or result.get("full") or "").strip(),
        "duration_s": duration,
        "elapsed_s": elapsed,
        "rtf": elapsed / max(duration, 0.001),
    }


class PCMRequest(BaseModel):
    audio_b64: str = Field(..., description="16 kHz mono signed PCM16LE audio")
    sample_rate: int = Field(default=SAMPLE_RATE)


@app.get("/health")
@app.get("/ready")
async def health():
    if worker is None or worker.process is None or worker.process.poll() is not None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "ready": False,
                "error": worker.last_error if worker else "model is not loaded",
            },
        )
    return {
        "status": "ok",
        "ready": True,
        "model": "nvidia/parakeet-unified-en-0.6b",
        "quantization": "Q8_0",
        "sample_rate": SAMPLE_RATE,
        "supports_offline": True,
        "supports_streaming": True,
        "backend": worker.info.get("backend"),
        "device": worker.info.get("device"),
        "threads": worker.info.get("threads"),
        "load_s": worker.info.get("load_s"),
        "warmup_s": worker.warmup_s,
        "uptime_s": round(time.time() - worker.started_at, 1),
        "stats": {
            "requests": worker.requests,
            "failures": worker.failures,
            "last_error": worker.last_error,
        },
    }


@app.post("/v1/audio/transcriptions")
async def transcribe_file(file: UploadFile = File(...)):
    try:
        audio = _decode_wav(await file.read())
        result = await asyncio.get_running_loop().run_in_executor(
            executor,
            _transcribe,
            audio,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        if worker:
            worker.last_error = f"{type(exc).__name__}: {exc}"[:500]
        log.exception("offline transcription failed")
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc


@app.post("/v1/audio/transcriptions/pcm")
async def transcribe_pcm(request: PCMRequest):
    if request.sample_rate != SAMPLE_RATE:
        raise HTTPException(status_code=400, detail="sample_rate must be 16000")
    try:
        raw = base64.b64decode(request.audio_b64, validate=True)
        if len(raw) % 2:
            raise ValueError("PCM16 payload has an odd byte count")
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return await asyncio.get_running_loop().run_in_executor(
            executor,
            _transcribe,
            audio,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        if worker:
            worker.last_error = f"{type(exc).__name__}: {exc}"[:500]
        log.exception("PCM transcription failed")
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc


@app.websocket("/v1/audio/transcriptions/stream")
async def transcribe_stream(websocket: WebSocket):
    await websocket.accept()
    if worker is None:
        await websocket.send_json({"type": "error", "error": "model is not ready"})
        await websocket.close(code=1013)
        return

    stream: ParakeetStream | None = None
    session_id = str(uuid.uuid4())
    loop = asyncio.get_running_loop()
    started = time.perf_counter()
    try:
        stream = await loop.run_in_executor(executor, worker.create_stream)
        await websocket.send_json(
            {
                "type": "ready",
                "session_id": session_id,
                "sample_rate": SAMPLE_RATE,
                "encoding": "pcm_s16le",
            }
        )
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))
            if message.get("bytes") is not None:
                raw = message["bytes"]
                if len(raw) % 2:
                    raise ValueError("PCM16 chunk has an odd byte count")
                audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                update = await loop.run_in_executor(executor, stream.feed, audio)
                await websocket.send_json(
                    {
                        "type": "partial",
                        "text": update.get("display") or update.get("full") or "",
                        "committed": update.get("committed") or "",
                        "tentative": update.get("tentative") or "",
                        "audio_received_ms": update.get("input_received_ms"),
                        "audio_committed_ms": update.get("audio_committed_ms"),
                        "buffered_ms": update.get("buffered_ms"),
                    }
                )
                continue

            text = message.get("text")
            if text is None:
                continue
            command = json.loads(text)
            if command.get("type") == "finish":
                result = await loop.run_in_executor(executor, stream.finalize)
                worker.requests += 1
                await websocket.send_json(
                    {
                        "type": "final",
                        "text": result.get("display") or result.get("full") or "",
                        "elapsed_s": time.perf_counter() - started,
                    }
                )
                await websocket.close()
                return
            if command.get("type") == "cancel":
                await loop.run_in_executor(executor, stream.close)
                await websocket.close()
                return
            raise ValueError("expected finish or cancel control message")
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        if worker:
            worker.failures += 1
            worker.last_error = f"{type(exc).__name__}: {exc}"[:500]
        log.exception("streaming transcription failed")
        try:
            await websocket.send_json(
                {"type": "error", "error": f"{type(exc).__name__}: {exc}"}
            )
            await websocket.close(code=1011)
        except Exception:
            pass
    finally:
        if stream and not stream.closed:
            await loop.run_in_executor(executor, stream.close)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, workers=1)
