"""
PocketTTS worker process (streaming + voice management).

Long-lived subprocess that keeps the PocketTTS model loaded in memory and
serves synthesis / voice-management requests over a line-delimited JSON
protocol on stdin/stdout. This lets the Agent Zero framework (which does
not have torch / pocket_tts installed) use PocketTTS without polluting
its own virtualenv.

Protocol
--------
Request (one JSON object per line on stdin):
    {"id": "r1", "op": "synth",
     "text": "Hello, world.",
     "voice": "/abs/path/to/voice.safetensors" | null,
     "stream": true}
        * op "synth" with stream=true: yields one stream message per audio
          chunk as the model decodes it:
              {"id": "r1", "op": "stream", "ok": true,
               "seq": 0, "sample_rate": 24000,
               "audio_b64": "...", "samples": N, "elapsed_s": 1.2}
          Then a final terminal message:
              {"id": "r1", "op": "end", "ok": true,
               "total_samples": N, "elapsed_s": 5.1, "rtf": 0.6}
        * op "synth" with stream=false: returns one big message:
              {"id": "r1", "op": "synth", "ok": true,
               "audio_b64": "...", "sample_rate": 24000,
               "samples": N, "duration_s": D, "elapsed_s": E, "rtf": R}
    {"id": "r2", "op": "clone_voice",
     "wav_path": "/abs/path/to/recorded.wav",
     "dest_path": "/abs/path/voice.safetensors",
     "label": "rin-clone-2026-06-12"}
        * Clones a voice from a wav file and persists as safetensors.
          Returns:
              {"id": "r2", "op": "clone_voice", "ok": true,
               "voice_path": "...", "size_bytes": N}
    {"id": "r3", "op": "ping"}
        {"id": "r3", "op": "pong"}
    {"id": "r4", "op": "shutdown"}
        worker exits.
    {"id": "ready"}
        worker prints {"id": "ready", "voice": "...", "sample_rate": 24000}
        immediately after the model is loaded.

Notes
-----
* Multiple requests are NOT served concurrently. The model is not
  thread-safe, and the streaming generator holds the GIL during audio
  decode. We serialize synth/clone_voice calls with an internal lock
  and use threading.Thread for the main request loop, so stdin is
  never blocked.
* The `id` field is required for all request messages; the worker
  echoes it back so the parent can correlate responses.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

# CPU-only — no CUDA required for the voice gateway box
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def log(msg: str) -> None:
    sys.stderr.write(f"[pocket-tts-worker] {msg}\n")
    sys.stderr.flush()


def _send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def _torch_int16(tensor) -> bytes:
    """Convert a 1-D float32/int16 torch tensor to raw int16 PCM bytes."""
    import torch
    if tensor.dtype == torch.int16:
        return tensor.detach().cpu().numpy().tobytes()
    f = tensor.detach().cpu().float().numpy()
    f = (f * 32767.0).clip(-32768, 32767)
    return f.astype("int16").tobytes()


def _emit_stream_chunk(req_id: str, seq: int, tensor, sample_rate: int, elapsed_s: float) -> None:
    pcm = _torch_int16(tensor)
    _send({
        "id": req_id,
        "op": "stream",
        "ok": True,
        "seq": seq,
        "sample_rate": sample_rate,
        "audio_b64": base64.b64encode(pcm).decode("ascii"),
        "samples": int(tensor.shape[-1]),
        "elapsed_s": elapsed_s,
    })


def main() -> int:
    import torch
    from pocket_tts import TTSModel
    from pocket_tts.models.tts_model import export_model_state

    quantize = os.environ.get("POCKET_TTS_QUANTIZE", "1") == "1"
    temp = float(os.environ.get("POCKET_TTS_TEMP", "0.7"))
    lsd = int(os.environ.get("POCKET_TTS_LSD", "1"))
    eos = float(os.environ.get("POCKET_TTS_EOS", "-4.0"))
    initial_voice = os.environ.get("POCKET_TTS_VOICE", "").strip()

    log(f"loading model quantize={quantize} temp={temp} lsd={lsd} eos={eos}")
    t0 = time.perf_counter()
    model = TTSModel.load_model(
        quantize=quantize, temp=temp, lsd_decode_steps=lsd, eos_threshold=eos
    )
    sample_rate = int(model.sample_rate)
    log(f"model loaded in {time.perf_counter() - t0:.1f}s, sample_rate={sample_rate}")

    voice_state = None
    voice_path = ""
    if initial_voice and Path(initial_voice).exists():
        log(f"loading voice state from {initial_voice}")
        voice_state = model.get_state_for_audio_prompt(initial_voice)
        voice_path = initial_voice
        log("voice state ready")

    _send({
        "id": "ready",
        "voice": voice_path,
        "sample_rate": sample_rate,
    })

    synth_lock = threading.Lock()
    seq_lock = threading.Lock()

    def handle_synth(req_id: str, payload: dict) -> None:
        nonlocal voice_state, voice_path
        text = (payload.get("text") or "").strip()
        if not text:
            _send({"id": req_id, "op": "synth", "ok": False, "error": "empty text"})
            return

        # Optionally swap voice for this request only.
        new_voice = payload.get("voice")
        if new_voice and new_voice != voice_path:
            try:
                target_state = model.get_state_for_audio_prompt(new_voice)
            except Exception as exc:
                _send({"id": req_id, "op": "synth", "ok": False, "error": f"voice load failed: {exc}"})
                return
        else:
            target_state = voice_state
            if target_state is None:
                _send({"id": req_id, "op": "synth", "ok": False, "error": "no voice loaded"})
                return

        stream = bool(payload.get("stream", False))
        t0 = time.perf_counter()
        try:
            with synth_lock:
                if stream:
                    total_samples = 0
                    seq = 0
                    chunk_start = time.perf_counter()
                    last_emit = chunk_start
                    pending_tensors = []
                    pending_samples = 0
                    for tensor in model.generate_audio_stream(target_state, text):
                        n = int(tensor.shape[-1])
                        total_samples += n
                        pending_tensors.append(tensor)
                        pending_samples += n
                        # Emit roughly every 24 ms, but coalesce tiny tensors so
                        # the final short tail is never dropped.
                        if time.perf_counter() - last_emit > 0.024 or pending_samples >= 1024:
                            chunk = torch.cat(pending_tensors, dim=-1)
                            _emit_stream_chunk(
                                req_id, seq, chunk, sample_rate,
                                time.perf_counter() - chunk_start,
                            )
                            seq += 1
                            pending_tensors = []
                            pending_samples = 0
                            last_emit = time.perf_counter()
                    if pending_tensors:
                        chunk = torch.cat(pending_tensors, dim=-1)
                        _emit_stream_chunk(
                            req_id, seq, chunk,
                            sample_rate, time.perf_counter() - chunk_start,
                        )
                        seq += 1
                    elapsed = time.perf_counter() - t0
                    duration = total_samples / max(sample_rate, 1)
                    _send({
                        "id": req_id,
                        "op": "end",
                        "ok": True,
                        "total_samples": total_samples,
                        "elapsed_s": elapsed,
                        "duration_s": duration,
                        "rtf": elapsed / max(duration, 0.01),
                    })
                else:
                    audio = model.generate_audio(target_state, text)
                    pcm = _torch_int16(audio)
                    elapsed = time.perf_counter() - t0
                    n = int(audio.shape[-1])
                    duration = n / max(sample_rate, 1)
                    _send({
                        "id": req_id,
                        "op": "synth",
                        "ok": True,
                        "audio_b64": base64.b64encode(pcm).decode("ascii"),
                        "sample_rate": sample_rate,
                        "samples": n,
                        "duration_s": duration,
                        "elapsed_s": elapsed,
                        "rtf": elapsed / max(duration, 0.01),
                    })
        except Exception as exc:
            log(f"synth failed: {exc}")
            traceback.print_exc(file=sys.stderr)
            _send({
                "id": req_id,
                "op": "synth",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            })

    def handle_clone_voice(req_id: str, payload: dict) -> None:
        wav_path = (payload.get("wav_path") or "").strip()
        dest_path = (payload.get("dest_path") or "").strip()
        if not wav_path or not dest_path:
            _send({"id": req_id, "op": "clone_voice", "ok": False,
                   "error": "wav_path and dest_path are required"})
            return
        if not Path(wav_path).exists():
            _send({"id": req_id, "op": "clone_voice", "ok": False,
                   "error": f"wav not found: {wav_path}"})
            return
        try:
            with synth_lock:
                t0 = time.perf_counter()
                new_state = model.get_state_for_audio_prompt(wav_path)
                Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
                export_model_state(new_state, dest_path)
                elapsed = time.perf_counter() - t0
                size = Path(dest_path).stat().st_size
                _send({
                    "id": req_id,
                    "op": "clone_voice",
                    "ok": True,
                    "voice_path": dest_path,
                    "size_bytes": size,
                    "elapsed_s": elapsed,
                })
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _send({
                "id": req_id,
                "op": "clone_voice",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            })

    def handle_reload_voice(req_id: str, payload: dict) -> None:
        nonlocal voice_state, voice_path
        new_voice = (payload.get("voice") or "").strip()
        if not new_voice or not Path(new_voice).exists():
            _send({"id": req_id, "op": "reload_voice", "ok": False,
                   "error": f"voice not found: {new_voice}"})
            return
        try:
            with synth_lock:
                voice_state = model.get_state_for_audio_prompt(new_voice)
            voice_path = new_voice
            _send({"id": req_id, "op": "reload_voice", "ok": True,
                   "voice": new_voice})
        except Exception as exc:
            _send({"id": req_id, "op": "reload_voice", "ok": False,
                   "error": f"{type(exc).__name__}: {exc}"})

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            _send({"id": None, "ok": False, "error": f"bad json: {exc}"})
            continue

        req_id = msg.get("id")
        op = msg.get("op", "synth")

        if op == "ping":
            _send({"id": req_id, "op": "pong"})
            continue
        if op == "shutdown":
            log("shutdown requested")
            return 0

        if op == "synth":
            threading.Thread(target=handle_synth, args=(req_id, msg), daemon=True).start()
        elif op == "clone_voice":
            threading.Thread(target=handle_clone_voice, args=(req_id, msg), daemon=True).start()
        elif op == "reload_voice":
            threading.Thread(target=handle_reload_voice, args=(req_id, msg), daemon=True).start()
        else:
            _send({"id": req_id, "ok": False, "error": f"unknown op: {op}"})

    return 0


if __name__ == "__main__":
    sys.exit(main())
