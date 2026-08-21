"""CPU PocketTTS HTTP service for Agent Zero voice responses."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("pocket-tts-server")

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8001"))
VOICE_PATH = Path(
    os.environ.get("POCKET_TTS_VOICE", "/models/voices/rin-clone-2.safetensors")
)
QUANTIZE = os.environ.get("POCKET_TTS_QUANTIZE", "1") == "1"
CPU_THREADS = max(1, int(os.environ.get("POCKET_TTS_THREADS", "2")))
INTEROP_THREADS = max(1, int(os.environ.get("POCKET_TTS_INTEROP_THREADS", "1")))
TEMP = float(os.environ.get("POCKET_TTS_TEMP", "0.7"))
LSD = int(os.environ.get("POCKET_TTS_LSD", "1"))
EOS = float(os.environ.get("POCKET_TTS_EOS", "-4.0"))
LANGUAGE = os.environ.get("POCKET_TTS_LANGUAGE", "english")
RETURN_FORMAT_DEFAULT = os.environ.get("POCKET_TTS_RETURN", "b64_pcm_s16le")

torch.set_num_threads(CPU_THREADS)
torch.set_num_interop_threads(INTEROP_THREADS)

app = FastAPI(title="PocketTTS Server", version="1.1.0")

_model = None
_voice_state = None
_voice_path = ""
_sample_rate = 24000
_ready = False
_load_error: str | None = None
_synth_lock = threading.Lock()
_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="pocket-tts",
)
_booted_at = time.time()


def _tensor_to_pcm_s16le(tensor: torch.Tensor) -> bytes:
    """Convert a floating-point or int16 audio tensor to mono PCM s16le."""
    value = tensor.detach()
    if value.dtype == torch.int16:
        array = value.cpu().numpy()
    else:
        floating = value.cpu().float().numpy()
        if floating.ndim > 1:
            floating = (
                floating[0]
                if floating.shape[0] <= floating.shape[-1]
                else floating.reshape(-1)
            )
        array = np.clip(floating * 32767.0, -32768, 32767).astype(np.int16)
    if array.ndim > 1:
        array = array.reshape(-1)
    return array.tobytes()


def _load() -> None:
    global _model, _voice_state, _voice_path, _sample_rate, _ready, _load_error

    from pocket_tts import TTSModel

    log.info(
        "Loading PocketTTS language=%s quantize=%s threads=%s interop_threads=%s voice=%s",
        LANGUAGE,
        QUANTIZE,
        CPU_THREADS,
        INTEROP_THREADS,
        VOICE_PATH,
    )
    started = time.perf_counter()
    model = TTSModel.load_model(
        language=LANGUAGE,
        quantize=QUANTIZE,
        temp=TEMP,
        lsd_decode_steps=LSD,
        eos_threshold=EOS,
    )
    # PocketTTS deliberately sets PyTorch to one intra-op thread while loading.
    # Re-apply the service-level tuning after construction so the configured
    # two-thread setting is also used by synthesis.
    torch.set_num_threads(CPU_THREADS)
    sample_rate = int(model.sample_rate)
    log.info(
        "Model loaded in %.1fs sample_rate=%s device=%s",
        time.perf_counter() - started,
        sample_rate,
        model.device,
    )

    if not VOICE_PATH.exists():
        raise FileNotFoundError(f"voice clone not found: {VOICE_PATH}")

    started = time.perf_counter()
    voice_state = model.get_state_for_audio_prompt(str(VOICE_PATH))
    log.info(
        "Voice state loaded in %.1fs from %s",
        time.perf_counter() - started,
        VOICE_PATH,
    )

    started = time.perf_counter()
    try:
        with torch.no_grad():
            warmup = model.generate_audio(voice_state, "Hello.")
        samples = int(warmup.shape[-1])
        log.info(
            "Warmup done in %.1fs samples=%s (%.2fs audio)",
            time.perf_counter() - started,
            samples,
            samples / max(sample_rate, 1),
        )
    except Exception as exc:
        log.warning("Warmup synth failed (continuing): %s", exc)

    _model = model
    _voice_state = voice_state
    _voice_path = str(VOICE_PATH)
    _sample_rate = sample_rate
    _ready = True
    _load_error = None
    log.info("Ready on %s:%s device=cpu", HOST, PORT)


def _synthesize(text: str, voice_path: str | None) -> dict:
    if _model is None or _voice_state is None:
        raise RuntimeError("model not ready")

    text = (text or "").strip()
    if not text:
        raise ValueError("empty text")

    state = _voice_state
    used_voice = _voice_path
    if voice_path and voice_path != _voice_path:
        requested_voice = Path(voice_path)
        if not requested_voice.exists():
            raise FileNotFoundError(f"voice not found: {voice_path}")
        state = _model.get_state_for_audio_prompt(str(requested_voice))
        used_voice = str(requested_voice)

    started = time.perf_counter()
    with _synth_lock, torch.no_grad():
        audio = _model.generate_audio(state, text)
    elapsed = time.perf_counter() - started
    pcm = _tensor_to_pcm_s16le(audio)
    samples = int(audio.shape[-1])
    duration = samples / max(_sample_rate, 1)
    return {
        "pcm": pcm,
        "sample_rate": _sample_rate,
        "samples": samples,
        "duration_s": duration,
        "elapsed_s": elapsed,
        "rtf": elapsed / max(duration, 0.01),
        "voice": used_voice,
        "device": str(_model.device),
    }


class TTSRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voice_path: str | None = Field(
        default=None,
        description="Optional .safetensors voice path mounted in the container",
    )
    return_format: str = Field(
        default=RETURN_FORMAT_DEFAULT,
        description="b64_pcm_s16le (JSON) or pcm_s16le (raw binary body)",
    )


@app.get("/health")
async def health():
    if not _ready:
        return JSONResponse(
            status_code=503,
            content={
                "status": "starting",
                "model": "pocket_tts",
                "device": "cpu",
                "error": _load_error,
            },
        )
    return {
        "status": "ok",
        "model": "pocket_tts",
        "device": "cpu",
        "precision": "dynamic_int8" if QUANTIZE else "fp32",
        "sample_rate": _sample_rate,
        "voice": _voice_path,
        "quantize": QUANTIZE,
        "cpu_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "uptime_s": round(time.time() - _booted_at, 1),
    }


@app.post("/v1/tts")
async def tts(req: TTSRequest):
    if not _ready:
        raise HTTPException(status_code=503, detail=_load_error or "model not ready")
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            _executor,
            _synthesize,
            req.text,
            req.voice_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("synth failed")
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc

    output_format = (req.return_format or RETURN_FORMAT_DEFAULT).lower()
    if output_format in ("pcm", "pcm_s16le", "binary", "raw"):
        return Response(
            content=result["pcm"],
            media_type="application/octet-stream",
            headers={
                "X-Sample-Rate": str(result["sample_rate"]),
                "X-Samples": str(result["samples"]),
                "X-Duration-S": f"{result['duration_s']:.4f}",
                "X-Elapsed-S": f"{result['elapsed_s']:.4f}",
                "X-RTF": f"{result['rtf']:.4f}",
                "X-Device": str(result["device"]),
                "X-Voice": result["voice"],
            },
        )

    return {
        "ok": True,
        "audio_b64": base64.b64encode(result["pcm"]).decode("ascii"),
        "encoding": "pcm_s16le",
        "sample_rate": result["sample_rate"],
        "channels": 1,
        "samples": result["samples"],
        "duration_s": result["duration_s"],
        "elapsed_s": result["elapsed_s"],
        "rtf": result["rtf"],
        "device": result["device"],
        "voice": result["voice"],
        "model": "pocket_tts",
    }


@app.on_event("startup")
async def startup():
    global _load_error
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_executor, _load)
    except Exception as exc:
        _load_error = f"{type(exc).__name__}: {exc}"
        log.exception("startup load failed: %s", exc)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, workers=1)
