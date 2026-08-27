"""
Voice Gateway WebSocket API for Agent Zero.

Mounts at /voice alongside existing Socket.IO.
Integrates parakeet.cpp STT, energy VAD, and PocketTTS with main agent context.

Protocol:
  Client → Server: raw PCM int16 @ 16kHz mono (chunks of 640 samples / 40ms)
  Server → Client: JSON messages OR binary audio (int16 @ 24kHz mono)

JSON messages from server:
  {"type": "status", "state": "IDLE|LISTENING|PROCESSING|SPEAKING|BARGE_IN"}
  {"type": "transcript", "text": "..."}
  {"type": "llm_text", "text": "..."}
  {"type": "audio_start", "sample_rate": 24000}
  {"type": "audio_end"}
  {"type": "error", "message": "..."}

Binary frames: PCM int16 @ 24kHz mono (during SPEAKING)
"""
import asyncio
import json
import logging
import threading
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from starlette.websockets import WebSocket, WebSocketDisconnect

from usr.plugins.unified_voice.helpers.vad import (
    SAMPLE_RATE, CHUNK_DURATION_MS,
    VAD_SILENCE_MS, VAD_MIN_SPEECH_MS,
    STREAMING_EARLY_ENDPOINT_MS, VoiceActivityDetector, update_start_evidence,
)
from usr.plugins.unified_voice.helpers.delivery import DeliveryLedger, resolve_heard_turns
from usr.plugins.unified_voice.helpers.interruption import Decision, classify
from usr.plugins.unified_voice.helpers import session_registry

logger = logging.getLogger("voice_gateway")
logger.setLevel(logging.INFO)
PLUGIN_ROOT = Path(__file__).resolve().parents[1]
SESSION_KEY = "voice_session"
VOICE_CONTEXT_KEY = "voice_gateway_call"
GENERATION_KEY = "voice_gateway_generation"
TTS_BUFFERS_KEY = "_voice_gateway_tts_buffers"
TTS_FIRST_DONE_KEY = "_voice_gateway_tts_first_done"
BARGE_IN_MIN_SPEECH_MS = 800
BARGE_IN_REVERIFY_MS = 500
BARGE_IN_DEFAULT_VERIFY_MIN_SECONDS = 0.9
UTTERANCE_DEFAULT_VERIFY_MIN_SECONDS = 0.9
_CONTEXT_LOCK = threading.RLock()
# Pre-roll covers quiet opening speech while energy VAD builds enough onset
# evidence to open the streaming STT session.
PREROLL_MAX_SECONDS = 1.5
# Grace window held after VAD end-of-speech before committing the
# utterance for transcription. Long enough that natural mid-sentence
# pauses do not cut off speech that resumes a moment later. This is the
# in-file fallback used when the unified_voice runtime config omits a
# value; explicit config values are always honored.
ENDPOINT_EXTEND_GRACE_MS = 800
# How often the grace waiter polls for resumed speech. Smaller than the
# ~160 ms audio chunk cadence so a resumed utterance cancels the pending
# endpoint as soon as the activity counter moves.
GRACE_POLL_MS = 50
# Rolling tail captured in every state (including PROCESSING/SPEAKING)
# so the leading edge of a barge-in is never lost to the gap between
# endpoint fire and barge verification committing.
BARGE_TAIL_SECONDS = 0.5


from usr.plugins.unified_voice.helpers import config as _config
from usr.plugins.unified_voice.helpers import tts_runtime as _tts_runtime


def _resolve_tts_runtime(cfg: dict | None = None) -> str:
    return _tts_runtime.resolve_engine(cfg)


def _resolve_agent_context(websocket: WebSocket, explicit_context=None):
    if explicit_context is not None:
        return explicit_context

    context_id = ""
    try:
        context_id = str(websocket.query_params.get("context_id") or "").strip()
    except Exception:
        context_id = ""

    try:
        from agent import AgentContext

        if context_id:
            context = AgentContext.use(context_id)
            if context:
                return context

        default_id = _resolve_default_context_id()
        if default_id:
            context = AgentContext.use(default_id)
            if context:
                return context

        first = AgentContext.first()
        if first:
            AgentContext.use(first.id)
            return first
    except Exception:
        logger.debug("Direct AgentContext lookup failed", exc_info=True)

    try:
        from helpers.context_utils import use_context

        explicit = bool(context_id)
        return use_context(
            _CONTEXT_LOCK,
            context_id or _resolve_default_context_id() or "",
            create_if_not_exists=explicit,
        )
    except Exception as exc:
        logger.warning("Voice gateway could not resolve an Agent Zero context: %s", exc)
        return None


def _resolve_default_context_id() -> str:
    """Primary chat context id from the Telegram binding (durable state)."""
    try:
        import json
        from pathlib import Path

        from helpers.files import get_abs_path

        state_path = Path(
            get_abs_path("usr", "plugins", "_telegram_integration", "state.json")
        )
        state = json.loads(state_path.read_text(encoding="utf-8"))
        chats = state.get("chats") or {}
        for bound_id in chats.values():
            if bound_id:
                return str(bound_id)
    except Exception:
        pass
    return ""


class State(Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    BARGE_IN = "BARGE_IN"


class VoiceSession:
    """
    Per-connection voice session.
    Integrates with Agent Zero context via communicate() and response_stream_chunk hook.
    """

    def __init__(self, ws: WebSocket, agent_context=None):
        self.ws = ws
        self.ws_loop = asyncio.get_running_loop()
        self.context = agent_context  # Agent Zero context for communicate()
        self.state = State.IDLE

        self.config = _config.get_config()
        runtime = self._rin_voice_config()
        threshold = float(runtime.get("vad_energy_threshold") or 0.015)
        vad_options = {
            "neural_enabled": bool(runtime.get("vad_neural_enabled", True)),
            "neural_threshold": float(runtime.get("vad_speech_probability") or 0.5),
            "neural_negative_threshold": float(
                runtime.get("vad_negative_probability") or 0.35
            ),
        }
        # Engines from voice-pipeline (reused, not duplicated)
        self.vad = VoiceActivityDetector(threshold=threshold, **vad_options)
        self.barge_vad = VoiceActivityDetector(threshold=threshold, **vad_options)
        # Speaker matching is optional and comparatively heavy. Do not import
        # or initialize its model unless Unified Voice explicitly enables it.
        self.speaker_manager = None
        self.stt = self._build_stt_engine(self.config)
        self.stt_stream = None
        self._prewarm_task: asyncio.Task | None = None
        self.processing_task: asyncio.Task | None = None

        # Audio buffer
        self.audio_buffer = np.array([], dtype=np.float32)
        self.silence_chunks = 0
        self.speech_chunks = 0
        # Retain audio from before energy VAD commits the start of speech.
        # This must be long enough for quiet opening words plus the configured
        # minimum-speech confirmation window.
        try:
            preroll_ms = int(runtime.get("vad_preroll_ms") or (PREROLL_MAX_SECONDS * 1000))
        except (TypeError, ValueError):
            preroll_ms = int(PREROLL_MAX_SECONDS * 1000)
        self.preroll_max_samples = int(SAMPLE_RATE * max(0.25, min(3.0, preroll_ms / 1000)))
        self.utterance_preroll_samples = 0
        self.preroll_buffer = np.array([], dtype=np.float32)
        self.preroll_released = False
        # Rolling tail captured in every state so the leading edge of a
        # barge-in is never lost when processing fires mid-utterance.
        self.tail_max_samples = int(SAMPLE_RATE * BARGE_TAIL_SECONDS)
        self.tail_buffer = np.array([], dtype=np.float32)
        # Monotonic counter bumped whenever speech resumes during a grace
        # window; the grace waiter polls it to cancel a pending endpoint.
        self._grace_activity_seq = 0
        self.barge_buffer = np.array([], dtype=np.float32)
        self.barge_speech_chunks = 0
        self.barge_silence_chunks = 0
        self.barge_last_verify_samples = 0
        self.barge_tail_buffer = np.array([], dtype=np.float32)
        self.barge_generation = 0
        self.barge_verify_task: asyncio.Task | None = None
        self.interrupted = False
        self.closed = False
        self.superseded = False
        self.accepting_tts = False
        self.agent_output_started = False
        self.voice_generation = 0
        self.output_sample_rate = 24000
        self.sent_audio_samples = 0
        self.awaiting_playback_finish_generation: int | None = None
        self.playback_finish_task: asyncio.Task | None = None
        self.tts_chunk_seq = 0
        self.pending_spoken_chunks: dict[int, str] = {}
        self.played_tts_chunk_ids: set[int] = set()
        # Track chunks the browser has actually started playing during the
        # current turn so an interruption records only heard text.
        self.spoken_chunks: list[str] = []
        self.delivery = DeliveryLedger()
        self.stream_turns: dict[str, dict[str, Any]] = {}
        self.active_stream_key = ""
        self.barge_ducked = False
        self.barge_classify_task: asyncio.Task | None = None
        self.playback_checkpoint_seq = 0
        self.pending_playback_checkpoint: int | None = None
        self.playback_checkpoint_event = asyncio.Event()

        # TTS queue populated by response_stream_chunk/end extensions. Keeping
        # synthesis out of the stream hook lets the LLM continue streaming text.
        self._tts_queue: asyncio.Queue[tuple[str, str, str]] = asyncio.Queue()
        self._tts_worker_task: asyncio.Task | None = asyncio.create_task(self._tts_worker_loop())

    def _build_stt_engine(self, cfg: dict):
        try:
            from usr.plugins.unified_voice.helpers.stt_providers import get_stt_provider

            return get_stt_provider()
        except Exception as exc:
            raise RuntimeError("Configured Unified Voice STT engine is unavailable") from exc

    def _rin_voice_config(self) -> dict:
        try:
            from usr.plugins.unified_voice.helpers import runtime_config

            return runtime_config.get_config()
        except Exception:
            return {}

    async def prewarm_engines(self):
        loop = asyncio.get_running_loop()

        def _prewarm():
            cfg = _config.get_config()
            asr = cfg.get("asr", {}) if isinstance(cfg, dict) else {}
            if asr.get("prewarm", True):
                self.stt.prewarm()
            if _tts_runtime.resolve_engine(cfg) == "pocket_tts":
                try:
                    _tts_runtime.resolve_voice(cfg)
                except Exception as exc:
                    logger.warning("TTS voice resolve failed: %s", exc)
            try:
                _tts_runtime.prewarm(cfg)
            except Exception as exc:
                logger.warning("TTS prewarm failed: %s", exc)

            runtime = self._rin_voice_config()
            if runtime.get("vad_neural_enabled", True):
                try:
                    from usr.plugins.unified_voice.helpers import neural_vad
                    neural_vad.load(download=True)
                except Exception as exc:
                    logger.warning("Silero VAD prewarm failed; using energy fallback: %s", exc)
            if runtime.get("smart_turn_enabled") and runtime.get("smart_turn_prewarm"):
                try:
                    from usr.plugins.unified_voice.helpers.turn_detection import SmartTurnDetector
                    SmartTurnDetector.get().load(download=True)
                except Exception as exc:
                    logger.warning("Smart Turn prewarm failed: %s", exc)

        try:
            await loop.run_in_executor(None, _prewarm)
        except Exception as exc:
            logger.warning("Voice gateway prewarm failed: %s", exc)

    async def _run_on_ws_loop(self, coro_factory):
        running_loop = asyncio.get_running_loop()
        if running_loop is self.ws_loop:
            return await coro_factory()

        future = asyncio.run_coroutine_threadsafe(coro_factory(), self.ws_loop)
        return await asyncio.wrap_future(future)

    async def send_json(self, msg: dict):
        try:
            await self._run_on_ws_loop(lambda: self.ws.send_json(msg))
        except Exception as e:
            logger.warning("send_json failed: %s", e)

    async def send_audio(self, pcm_bytes: bytes):
        try:
            await self._run_on_ws_loop(lambda: self.ws.send_bytes(pcm_bytes))
        except Exception as e:
            logger.warning("send_audio failed: %s", e)

    async def set_state(self, new_state: State):
        old = self.state
        self.state = new_state
        logger.info("State: %s -> %s", old.value, new_state.value)
        await self.send_json({"type": "status", "state": new_state.value})

    def _context_data(self) -> dict | None:
        if self.context and hasattr(self.context, "data"):
            return self.context.data
        return None

    def _advance_voice_generation(self):
        self.voice_generation += 1
        context_data = self._context_data()
        if context_data is not None:
            context_data[GENERATION_KEY] = self.voice_generation
        return self.voice_generation

    def _clear_tts_buffers(self):
        context_data = self._context_data()
        if context_data is None:
            return

        buffers = context_data.get(TTS_BUFFERS_KEY)
        first_done = context_data.get(TTS_FIRST_DONE_KEY)
        context_id = str(getattr(self.context, "id", "") or "")
        if isinstance(buffers, dict) and context_id:
            buffers.pop(context_id, None)
        if isinstance(first_done, dict) and context_id:
            first_done.pop(context_id, None)

    def _set_voice_context(self, transcript: str, verification: dict | None = None):
        context_data = self._context_data()
        if context_data is None:
            return

        context_data[SESSION_KEY] = self
        context_data[GENERATION_KEY] = self.voice_generation
        voice_context = {
            "active": True,
            "session_id": id(self),
            "generation": self.voice_generation,
            "transcript": str(transcript or "").strip(),
        }

        if verification:
            profile = verification.get("profile")
            if profile:
                voice_context["speaker_profile"] = profile
            if verification.get("score") is not None:
                voice_context["speaker_score"] = verification.get("score")

        context_data[VOICE_CONTEXT_KEY] = voice_context

    async def arm_for_agent_turn(self, source: str = "background"):
        """Attach an already-connected call to any new context turn.

        This is what lets subagent completions and framework notifications be
        spoken even when they arrive after the originating voice turn ended.
        """
        if self.closed or self.superseded:
            return
        self.interrupted = False
        self.accepting_tts = True
        self.agent_output_started = False
        context_data = self._context_data()
        if context_data is not None:
            context_data[SESSION_KEY] = self
            context_data[GENERATION_KEY] = self.voice_generation
            context_data[VOICE_CONTEXT_KEY] = {
                "active": True,
                "session_id": id(self),
                "generation": self.voice_generation,
                "source": source,
            }
        await self._run_on_ws_loop(lambda: self.set_state(State.PROCESSING))

    def begin_stream_turn(self, key: str, iteration: int) -> None:
        if not key:
            return
        self.active_stream_key = key
        self.stream_turns.setdefault(
            key,
            {
                "key": key,
                "iteration": int(iteration or 0),
                "response": "",
                "reasoning": "",
                "stream_complete": False,
                "history_id": "",
                "log_no": None,
            },
        )

    def record_stream_reasoning(self, key: str, full: str) -> None:
        if key in self.stream_turns:
            self.stream_turns[key]["reasoning"] = str(full or "")

    def record_stream_response(self, key: str, full: str, loop_data: Any) -> None:
        if key not in self.stream_turns:
            return
        self.stream_turns[key]["response"] = str(full or "")
        item = (getattr(loop_data, "params_temporary", {}) or {}).get(
            "log_item_generating"
        )
        if item is not None:
            self.stream_turns[key]["log_no"] = getattr(item, "no", None)

    def record_stream_log(self, key: str, loop_data: Any) -> None:
        if key not in self.stream_turns:
            return
        item = (getattr(loop_data, "params_temporary", {}) or {}).get(
            "log_item_generating"
        )
        if item is not None:
            self.stream_turns[key]["log_no"] = getattr(item, "no", None)

    def complete_stream_turn(self, key: str) -> None:
        if key in self.stream_turns:
            self.stream_turns[key]["stream_complete"] = True

    def bind_stream_history(self, key: str, message_id: str) -> None:
        if key in self.stream_turns and message_id:
            self.stream_turns[key]["history_id"] = message_id

    def _take_stream_turns(self) -> list[dict[str, Any]]:
        turns = [dict(turn) for turn in self.stream_turns.values()]
        self.stream_turns.clear()
        self.active_stream_key = ""
        return turns

    def _clear_voice_context(self):
        context_data = self._context_data()
        if context_data is None:
            return

        if context_data.get(SESSION_KEY) is self:
            context_data.pop(SESSION_KEY, None)

        voice_context = context_data.get(VOICE_CONTEXT_KEY)
        if isinstance(voice_context, dict) and voice_context.get("session_id") == id(self):
            context_data.pop(VOICE_CONTEXT_KEY, None)

    def _reset_barge_in(self, clear_tail: bool = True):
        self.barge_generation += 1
        self.barge_vad.reset()
        self.barge_buffer = np.array([], dtype=np.float32)
        self.barge_speech_chunks = 0
        self.barge_silence_chunks = 0
        self.barge_last_verify_samples = 0
        self.barge_ducked = False
        self.pending_playback_checkpoint = None
        self.playback_checkpoint_event.clear()
        if clear_tail:
            self.barge_tail_buffer = np.array([], dtype=np.float32)

    def _close_stt_stream(self):
        stream = self.stt_stream
        self.stt_stream = None
        if stream and hasattr(stream, "close"):
            try:
                stream.close()
            except Exception:
                logger.debug("STT stream close failed", exc_info=True)

    async def _emit_stt_error(self, provider: str, error: str, stage: str = "stream") -> None:
        """Send an explicit stt_error frame to the client.

        Surfaces provider failures so the browser UI can warn the user
        instead of letting them appear as silent latency spikes or
        mysterious Parakeet fallbacks. Best-effort — never raises.
        """
        try:
            await self.send_json({
                "type": "stt_error",
                "provider": str(provider or "unknown"),
                "stage": str(stage or "stream"),
                "error": str(error or "unknown error"),
            })
        except Exception:
            logger.debug("Failed to emit stt_error frame", exc_info=True)

    async def _emit_stt_fallback(self, from_provider: str, to_provider: str, reason: str) -> None:
        """Notify the client when streaming falls back to offline batch STT."""
        try:
            await self.send_json({
                "type": "stt_fallback",
                "from": str(from_provider or "unknown"),
                "to": str(to_provider or "unknown"),
                "reason": str(reason or ""),
            })
        except Exception:
            logger.debug("Failed to emit stt_fallback frame", exc_info=True)

    def _append_preroll(self, samples: np.ndarray):
        """Append samples to the pre-roll ring buffer, capped at
        PREROLL_MAX_SECONDS. Called for every incoming audio chunk
        regardless of session state so the buffer always reflects the
        most recent N seconds of captured audio. Non-blocking O(1)
        amortized — when the cap is hit we just keep the tail.
        """
        if samples is None or len(samples) == 0:
            return
        combined = np.concatenate([self.preroll_buffer, samples])
        if combined.size > self.preroll_max_samples:
            combined = combined[-self.preroll_max_samples:]
        self.preroll_buffer = combined

    def _take_preroll(self) -> np.ndarray:
        """Atomically read and clear the pre-roll buffer. Returns the
        audio that was held back from the streaming STT engine so it can
        be prepended once verification commits."""
        out = self.preroll_buffer
        self.preroll_buffer = np.array([], dtype=np.float32)
        return out

    def _reset_preroll(self):
        """Clear the pre-roll buffer and mark it as not-yet-released."""
        self.preroll_buffer = np.array([], dtype=np.float32)
        self.preroll_released = False

    def _append_tail(self, samples: np.ndarray):
        """Append samples to the rolling tail buffer, capped at
        BARGE_TAIL_SECONDS. Called for every incoming audio chunk
        regardless of session state so the buffer always reflects the
        most recent audio, including while processing/speaking. Used to
        seed the barge-in buffer so the leading edge before barge VAD
        crosses threshold is not lost."""
        if samples is None or len(samples) == 0:
            return
        combined = np.concatenate([self.tail_buffer, samples])
        if combined.size > self.tail_max_samples:
            combined = combined[-self.tail_max_samples:]
        self.tail_buffer = combined

    def _take_tail(self) -> np.ndarray:
        """Atomically read and clear the rolling tail buffer."""
        out = self.tail_buffer
        self.tail_buffer = np.array([], dtype=np.float32)
        return out

    async def _feed_stt_stream(self, samples: np.ndarray) -> bool:
        if not self.stt_stream:
            return False
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.stt_stream.feed, samples.copy())
        except Exception as exc:
            logger.warning("Parakeet stream feed failed; using batch transcription: %s", exc)
            self._close_stt_stream()
            return False

        # Feed Parakeet incrementally for endpointing/finalization, but only
        # publish committed final transcripts to the call UI.
        try:
            return bool(self.stt_stream and self.stt_stream.endpoint_reached())
        except Exception:
            return False

    async def _final_transcript(self) -> str:
        loop = asyncio.get_running_loop()
        if self.stt_stream:
            try:
                transcript = await loop.run_in_executor(None, self.stt_stream.finalize)
            except Exception as exc:
                # Streaming finalize failed — fall back to batch transcribe.
                # Surface this as an explicit stt_fallback frame so the client
                # knows the streaming path was abandoned (latency will be
                # higher on the batch path).
                logger.warning(
                    "STT stream finalize failed; falling back to batch transcribe: %s",
                    exc,
                )
                await self._emit_stt_error(
                    getattr(self.stt, "provider_id", "unknown"),
                    str(exc),
                    stage="finalize",
                )
                await self._emit_stt_fallback(
                    getattr(self.stt, "provider_id", "parakeet"),
                    "batch",
                    reason=f"stream finalize failed: {exc}",
                )
                self._close_stt_stream()
            else:
                self.stt_stream = None
                if transcript:
                    return self._apply_custom_dictionary(transcript)

        # No streaming session (or it failed): run Parakeet over the complete
        # buffered utterance and publish only the committed final transcript.
        transcript = await loop.run_in_executor(None, self.stt.transcribe, self.audio_buffer.copy())
        return self._apply_custom_dictionary(transcript)

    def _apply_custom_dictionary(self, text: str) -> str:
        from usr.plugins.unified_voice.helpers.dictionary import apply_terms
        return apply_terms(str(text or "").strip())

    def _speaker_gate_settings(self) -> tuple[bool, str, float, float, float]:
        from usr.plugins.unified_voice.helpers.runtime_config import get_config
        cfg = get_config()
        profile = str(cfg.get("speaker_active_profile") or "").strip()
        try:
            threshold = float(cfg.get("speaker_threshold") or 0.65)
        except (TypeError, ValueError):
            threshold = 0.65
        try:
            verification_min_seconds = float(
                cfg.get("speaker_min_seconds") or UTTERANCE_DEFAULT_VERIFY_MIN_SECONDS
            )
        except (TypeError, ValueError):
            verification_min_seconds = UTTERANCE_DEFAULT_VERIFY_MIN_SECONDS
        try:
            barge_in_min_seconds = verification_min_seconds
        except (TypeError, ValueError):
            barge_in_min_seconds = BARGE_IN_DEFAULT_VERIFY_MIN_SECONDS
        return (
            bool(cfg.get("speaker_matching_enabled") and profile),
            profile,
            threshold,
            max(0.5, verification_min_seconds),
            max(0.5, barge_in_min_seconds),
        )

    def _get_speaker_manager(self, threshold: float, min_seconds: float):
        if self.speaker_manager is None:
            from usr.plugins.unified_voice.helpers.paths import SPEAKERS_DIR
            from usr.plugins.unified_voice.helpers.speaker_manager import SpeakerManager

            self.speaker_manager = SpeakerManager.get(
                threshold=threshold,
                min_duration_s=min_seconds,
            )
            self.speaker_manager.load_enrollments(str(SPEAKERS_DIR))
        return self.speaker_manager

    async def _verify_speaker_audio(self, audio: np.ndarray, phase: str) -> dict:
        enabled, profile, threshold, verification_min_seconds, barge_in_min_seconds = self._speaker_gate_settings()
        if not enabled:
            return {"accepted": True, "skipped": True}

        min_seconds = barge_in_min_seconds if phase == "barge_in" else verification_min_seconds
        manager = self._get_speaker_manager(threshold, min_seconds)
        loop = asyncio.get_running_loop()
        verify_result = await loop.run_in_executor(
            None,
            manager.verify_profile,
            profile,
            audio.copy(),
            SAMPLE_RATE,
            threshold,
            min_seconds,
        )
        verify_result["profile"] = profile

        await self.send_json(
            {
                "type": "speaker_verification",
                "phase": phase,
                "profile": profile,
                "accepted": bool(verify_result.get("accepted")),
                "score": verify_result.get("score"),
                "threshold": verify_result.get("threshold"),
            }
        )
        return verify_result

    async def _accept_barge_in(self, audio: np.ndarray, verification: dict | None = None):
        if self.state not in {State.PROCESSING, State.SPEAKING}:
            return

        logger.info(
            "Barge-in accepted%s",
            f" score={verification.get('score')}" if verification else "",
        )
        self.barge_tail_buffer = np.array([], dtype=np.float32)
        await self.set_state(State.BARGE_IN)
        # Progress frames and this acknowledgement are emitted in order by
        # the worklet, so reaching the acknowledgement freezes an exact PCM
        # sample boundary without relying on a network timing guess.
        if self.pending_playback_checkpoint is not None:
            try:
                await asyncio.wait_for(self.playback_checkpoint_event.wait(), 0.75)
            except asyncio.TimeoutError:
                logger.warning("Timed out waiting for browser playback checkpoint")
        await self.interrupt_speaking()
        await self._start_listening(audio, include_preroll=False)
        if len(self.barge_tail_buffer):
            tail = self.barge_tail_buffer.copy()
            self.barge_tail_buffer = np.array([], dtype=np.float32)
            await self._handle_listening_samples(tail)

    async def _resume_after_barge_candidate(self, reason: str = "backchannel"):
        if self.barge_ducked:
            await self.send_json({"type": "audio_resume", "reason": reason})
        self._reset_barge_in()

    async def _classify_short_barge_candidate(self, audio: np.ndarray, generation: int):
        try:
            loop = asyncio.get_running_loop()
            transcript = await loop.run_in_executor(None, self.stt.transcribe, audio.copy())
            runtime = self._rin_voice_config()
            speech_ms = int(len(audio) * 1000 / SAMPLE_RATE)
            decision = classify(
                transcript,
                speech_ms,
                int(runtime.get("barge_in_commit_ms") or 850),
            )
            await self.send_json({
                "type": "barge_in_decision",
                "decision": decision.value,
                "transcript": transcript,
            })
            if generation != self.barge_generation or self.state not in {State.PROCESSING, State.SPEAKING}:
                return
            if decision == Decision.INTERRUPT:
                await self._maybe_verify_barge_in(force=True)
            else:
                await self._resume_after_barge_candidate(decision.value)
        except Exception as exc:
            logger.debug("Short barge candidate classification failed: %s", exc)
            if generation == self.barge_generation:
                await self._resume_after_barge_candidate("unclassified")

    async def _verify_barge_candidate(self, audio: np.ndarray, generation: int):
        try:
            verify_result = await self._verify_speaker_audio(audio, "barge_in")
        except Exception as exc:
            logger.warning("Barge-in speaker verification failed: %s", exc)
            return

        if generation != self.barge_generation:
            return

        if verify_result.get("accepted"):
            accepted_audio = self.barge_buffer.copy()
            if accepted_audio.size < audio.size:
                accepted_audio = audio
            await self._accept_barge_in(accepted_audio, verify_result)
        else:
            logger.info(
                "Barge-in candidate rejected score=%s threshold=%s",
                verify_result.get("score"),
                verify_result.get("threshold"),
            )

    async def _maybe_verify_barge_in(self, force: bool = False):
        enabled, _profile, _threshold, _verification_min_seconds, barge_in_min_seconds = self._speaker_gate_settings()
        if not enabled:
            await self._accept_barge_in(self.barge_buffer.copy())
            return

        if self.barge_verify_task and not self.barge_verify_task.done():
            return

        if not force and len(self.barge_buffer) < int(SAMPLE_RATE * barge_in_min_seconds):
            return

        min_delta = max(1, int(SAMPLE_RATE * (BARGE_IN_REVERIFY_MS / 1000)))
        if self.barge_last_verify_samples and len(self.barge_buffer) - self.barge_last_verify_samples < min_delta:
            return

        audio = self.barge_buffer.copy()
        self.barge_last_verify_samples = len(audio)
        generation = self.barge_generation
        self.barge_verify_task = asyncio.create_task(self._verify_barge_candidate(audio, generation))

    async def _handle_barge_in_audio(self, samples: np.ndarray):
        vad_result = self.barge_vad.process_chunk(samples)
        if vad_result["is_speech"]:
            if (
                self.barge_speech_chunks == 0
                and self.barge_buffer.size == 0
                and self.tail_buffer.size
            ):
                # Seed the barge buffer with the rolling tail so the leading
                # edge before barge VAD crossed threshold is kept for both
                # speaker verification and the resumed LISTENING segment.
                self.barge_buffer = self.tail_buffer.copy()
            self.barge_buffer = np.concatenate([self.barge_buffer, samples])
            self.barge_speech_chunks += 1
            self.barge_silence_chunks = 0

            if not self.barge_ducked:
                self.barge_ducked = True
                gain = float(self._rin_voice_config().get("barge_in_duck_gain") or 0.18)
                self.playback_checkpoint_seq += 1
                self.pending_playback_checkpoint = self.playback_checkpoint_seq
                self.playback_checkpoint_event.clear()
                await self.send_json({
                    "type": "audio_duck",
                    "gain": gain,
                    "pause": True,
                    "checkpoint_id": self.pending_playback_checkpoint,
                })

            commit_ms = int(self._rin_voice_config().get("barge_in_commit_ms") or BARGE_IN_MIN_SPEECH_MS)
            min_chunks = max(1, commit_ms // CHUNK_DURATION_MS)
            if self.barge_speech_chunks == min_chunks:
                # Sustained energy alone must never cancel an in-flight model
                # request. Transcribe it first so fan noise, handling noise,
                # and residual echo cannot become a false interruption.
                if not self.barge_classify_task or self.barge_classify_task.done():
                    generation = self.barge_generation
                    self.barge_classify_task = asyncio.create_task(
                        self._classify_short_barge_candidate(
                            self.barge_buffer.copy(), generation
                        )
                    )
            return

        if len(self.barge_buffer) > 0:
            self.barge_buffer = np.concatenate([self.barge_buffer, samples])
            self.barge_silence_chunks += 1
            silence_ms = self.barge_silence_chunks * CHUNK_DURATION_MS
            short_silence = int(self._rin_voice_config().get("barge_in_short_silence_ms") or 320)
            if silence_ms >= short_silence:
                if not self.barge_classify_task or self.barge_classify_task.done():
                    generation = self.barge_generation
                    self.barge_classify_task = asyncio.create_task(
                        self._classify_short_barge_candidate(self.barge_buffer.copy(), generation)
                    )
            return

        self.barge_speech_chunks = 0

    async def _clear_tts_queue(self):
        while True:
            try:
                self._tts_queue.get_nowait()
                self._tts_queue.task_done()
            except asyncio.QueueEmpty:
                break

    async def _restart_tts_worker(self):
        if self._tts_worker_task and not self._tts_worker_task.done():
            self._tts_worker_task.cancel()
            try:
                await self._tts_worker_task
            except asyncio.CancelledError:
                pass
        self._tts_worker_task = asyncio.create_task(self._tts_worker_loop())

    def mark_playback_started(self, chunk_id: int | str | None, generation: int | str | None = None):
        try:
            chunk_id = int(chunk_id)
        except (TypeError, ValueError):
            return
        if generation is not None:
            try:
                if int(generation) != self.voice_generation:
                    return
            except (TypeError, ValueError):
                return
        # Kept for v1 clients. A start acknowledgement deliberately records no
        # text; v2 clients report exact sample progress instead.
        self.played_tts_chunk_ids.add(chunk_id)

    def mark_playback_progress(
        self,
        chunk_id: int | str | None,
        generation: int | str | None,
        played_samples: int | str | None,
    ) -> None:
        try:
            self.delivery.progress(int(chunk_id), int(generation), int(played_samples))
        except (TypeError, ValueError):
            return

    def acknowledge_playback_checkpoint(self, checkpoint_id: int | str | None) -> None:
        try:
            checkpoint_id = int(checkpoint_id)
        except (TypeError, ValueError):
            return
        if checkpoint_id == self.pending_playback_checkpoint:
            self.playback_checkpoint_event.set()

    async def interrupt_speaking(self, record_interruption: bool = True):
        # Snapshot what was actually spoken so the LLM can see the cut-off
        # text in the next turn (with a clear marker). The chunks list is
        # cleared after recording so a future turn starts fresh.
        interrupted_generation = self.voice_generation
        delivery_chunks = self.delivery.take_generation(interrupted_generation)
        stream_turns = self._take_stream_turns()
        self.spoken_chunks = []
        self.pending_spoken_chunks.clear()
        self.played_tts_chunk_ids.clear()
        self.awaiting_playback_finish_generation = None
        if self.playback_finish_task and not self.playback_finish_task.done():
            self.playback_finish_task.cancel()

        self.interrupted = True
        self.accepting_tts = False
        self.agent_output_started = False
        self._cancel_processing_task()
        self._advance_voice_generation()
        self._clear_tts_buffers()
        self._clear_voice_context()
        await self._clear_tts_queue()
        await self.send_json({"type": "audio_clear"})
        await self._restart_tts_worker()
        self._interrupt_agent_context()

        if record_interruption and self.context and getattr(self.context, "log", None):
            try:
                transcribe = getattr(self.stt, "transcribe_pcm", None)
                heard_by_turn, evidence = await asyncio.get_running_loop().run_in_executor(
                    None,
                    resolve_heard_turns,
                    delivery_chunks,
                    transcribe if callable(transcribe) else None,
                )
                phase = self._interruption_phase(stream_turns, delivery_chunks)
                from usr.plugins.unified_voice.helpers.interruption_history import (
                    preserve_interruption,
                )

                preserve_interruption(
                    self.context,
                    stream_turns,
                    heard_by_turn,
                    evidence,
                    phase=phase,
                )
            except Exception as exc:  # pragma: no cover - best effort
                logger.warning("Failed to record interrupted text: %s", exc)

    @staticmethod
    def _interruption_phase(turns: list[dict[str, Any]], chunks: list[Any]) -> str:
        if turns:
            latest = turns[-1]
            if latest.get("reasoning") and not latest.get("response"):
                return "reasoning"
            if not latest.get("stream_complete"):
                return "generation"
        if any(getattr(chunk, "played_samples", 0) for chunk in chunks):
            return "playback"
        return "processing"

    def _interrupt_agent_context(self):
        if not self.context:
            return
        try:
            interrupt = getattr(self.context, "interrupt", None)
            if callable(interrupt):
                interrupt()
                return
            task = getattr(self.context, "task", None)
            if task and task.is_alive():
                task.kill()
        except Exception as exc:
            logger.warning("Failed to interrupt Agent Zero task: %s", exc)

    async def _tts_worker_loop(self):
        while True:
            action, text, turn_key = await self._tts_queue.get()
            try:
                if action == "speak":
                    await self._speak_chunk(text, turn_key)
                elif action == "end":
                    await self._finish_speaking()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("TTS worker failed: %s", exc)
                await self.send_json({"type": "error", "message": "TTS generation failed"})
            finally:
                self._tts_queue.task_done()

    async def enqueue_tts(self, text: str, turn_key: str = ""):
        text = str(text or "").strip()
        if self.closed or self.interrupted or not self.accepting_tts or not text:
            return
        self.agent_output_started = True
        await self._run_on_ws_loop(
            lambda: self._tts_queue.put(("speak", text, str(turn_key or "")))
        )

    async def enqueue_tts_end(self):
        if self.closed or self.interrupted or not self.accepting_tts:
            return
        await self._run_on_ws_loop(lambda: self._tts_queue.put(("end", "", "")))

    async def handle_audio_chunk(self, data: bytes):
        """Process incoming PCM chunk from client."""
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

        # Pre-roll exists only to retain audio before VAD commits the start of
        # an utterance. Continuing to fill it while LISTENING would duplicate
        # the utterance tail if streaming STT later falls back to batch mode.
        if self.state == State.IDLE:
            self._append_preroll(samples)
        # Rolling tail captured in every state so the leading edge of a
        # barge-in is never lost when processing fires mid-utterance.
        self._append_tail(samples)

        if self.state in {State.PROCESSING, State.SPEAKING}:
            await self._handle_barge_in_audio(samples)
            return

        if self.state == State.BARGE_IN:
            self.barge_tail_buffer = np.concatenate([self.barge_tail_buffer, samples])
            return

        if self.state == State.IDLE:
            vad_result = self.vad.process_chunk(samples)
            self.speech_chunks = update_start_evidence(
                self.speech_chunks, bool(vad_result["is_speech"])
            )
            if vad_result["is_speech"]:
                self.silence_chunks = 0
                min_speech_ms = int(self._rin_voice_config().get("vad_min_speech_ms") or VAD_MIN_SPEECH_MS)
                min_chunks = max(1, min_speech_ms // CHUNK_DURATION_MS)
                if self.speech_chunks >= min_chunks:
                    await self._start_listening(samples)
                    return
            return

        if self.state == State.LISTENING:
            await self._handle_listening_samples(samples)
            return

    async def _handle_listening_samples(self, samples: np.ndarray):
        self.audio_buffer = np.concatenate([self.audio_buffer, samples])
        # The opening pre-roll was consumed when LISTENING started. Feed all
        # subsequent frames incrementally without exposing tentative text.
        native_endpoint = False
        if self.stt_stream:
            native_endpoint = await self._feed_stt_stream(samples)
        vad_result = self.vad.process_chunk(samples)
        if vad_result["is_speech"]:
            self._cancel_processing_task()
            self._grace_activity_seq = getattr(self, "_grace_activity_seq", 0) + 1
            self.silence_chunks = 0
        else:
            self.silence_chunks += 1
            silence_ms = self.silence_chunks * CHUNK_DURATION_MS
            silence_timeout = int(self._rin_voice_config().get("vad_silence_timeout_ms") or VAD_SILENCE_MS)
            if silence_ms >= silence_timeout and len(self.audio_buffer) > SAMPLE_RATE * 0.3:
                await self._schedule_processing()
        # If Parakeet's native endpoint detection fired, treat that as an
        # authoritative endpoint. We still wait a small early-endpoint window
        # (STREAMING_EARLY_ENDPOINT_MS) so a few trailing samples land in the
        # stream before finalize, but we don't have to wait the full
        # VAD_SILENCE_MS to schedule processing.
        if (
            native_endpoint
            and len(self.audio_buffer) > SAMPLE_RATE * (STREAMING_EARLY_ENDPOINT_MS / 1000)
            and len(self.audio_buffer) > SAMPLE_RATE * 0.3
        ):
            await self._schedule_processing()

    def _cancel_processing_task(self):
        task = self.processing_task
        current = asyncio.current_task()
        if task and not task.done() and task is not current:
            task.cancel()
        if task is not current:
            self.processing_task = None

    async def _schedule_processing(self):
        if self.processing_task and not self.processing_task.done():
            return
        generation = self.voice_generation
        grace_ms = int(
            self._rin_voice_config().get("endpoint_extend_grace_ms")
            or ENDPOINT_EXTEND_GRACE_MS
        )
        self.processing_task = asyncio.create_task(
            self._start_processing_after_grace(generation, grace_ms)
        )

    async def _start_processing_after_grace(self, generation: int, grace_ms: int):
        try:
            if grace_ms > 0:
                # Hold the grace window but poll for resumed speech instead of
                # sleeping the full interval, so a mid-sentence pause that ends
                # early cancels the pending endpoint and extends the segment.
                deadline = grace_ms / 1000
                elapsed = 0.0
                last_activity = getattr(self, "_grace_activity_seq", 0)
                while elapsed < deadline:
                    step = min(GRACE_POLL_MS / 1000, deadline - elapsed)
                    await asyncio.sleep(step)
                    elapsed += step
                    if (
                        self.closed
                        or self.state != State.LISTENING
                        or generation != self.voice_generation
                    ):
                        return
                    if getattr(self, "_grace_activity_seq", 0) != last_activity:
                        return
            if self.closed or self.state != State.LISTENING or generation != self.voice_generation:
                return
            runtime = self._rin_voice_config()
            if runtime.get("smart_turn_enabled"):
                try:
                    from usr.plugins.unified_voice.helpers.turn_detection import SmartTurnDetector
                    result = await asyncio.get_running_loop().run_in_executor(
                        None,
                        SmartTurnDetector.get().predict,
                        self.audio_buffer.copy(),
                        float(runtime.get("smart_turn_threshold") or 0.5),
                    )
                    await self.send_json({"type": "turn_detection", **result})
                    if not result.get("complete"):
                        self.silence_chunks = 0
                        return
                except Exception as exc:
                    logger.warning("Smart Turn inference failed; committing endpoint: %s", exc)
            await self._start_processing()
        except asyncio.CancelledError:
            pass
        finally:
            if self.processing_task is asyncio.current_task():
                self.processing_task = None

    async def _start_listening(
        self,
        initial_samples: np.ndarray,
        include_preroll: bool = True,
    ):
        self._cancel_processing_task()
        self.vad.reset()
        self._reset_barge_in(clear_tail=False)
        self.accepting_tts = False
        self._advance_voice_generation()
        self._clear_tts_buffers()
        self._clear_voice_context()
        self.spoken_chunks = []
        self.pending_spoken_chunks.clear()
        self.played_tts_chunk_ids.clear()
        self.delivery.reset()
        self.stream_turns.clear()
        self.active_stream_key = ""
        self.sent_audio_samples = 0
        self.awaiting_playback_finish_generation = None
        if self.playback_finish_task and not self.playback_finish_task.done():
            self.playback_finish_task.cancel()
        # Consume the ring before resetting anything. The old ordering cleared
        # it first, discarding speech collected while VAD was deciding that the
        # user had started talking. Barge-in supplies its own buffered prefix,
        # so that path deliberately bypasses the ambient pre-roll.
        if include_preroll:
            utterance_start = self._take_preroll()
        else:
            self._reset_preroll()
            utterance_start = np.array([], dtype=np.float32)
        if not utterance_start.size:
            utterance_start = initial_samples.copy()
        self.utterance_preroll_samples = (
            len(utterance_start) if include_preroll else 0
        )
        self.audio_buffer = utterance_start.copy()
        self._close_stt_stream()
        # Open Parakeet streaming at LISTENING start; its native endpointing
        # complements energy VAD without exposing tentative transcripts.
        if getattr(self.stt, "supports_streaming", False) and not self.stt_stream:
            try:
                loop = asyncio.get_running_loop()
                self.stt_stream = await loop.run_in_executor(None, self.stt.create_stream)
            except Exception as exc:
                # Open failure is not a silent fallback — surface it to the
                # client so the user can see we couldn't reach the provider.
                logger.warning("STT stream open at LISTENING failed: %s", exc)
                await self._emit_stt_error(getattr(self.stt, "provider_id", "unknown"), str(exc))
                self._close_stt_stream()
        # Feed the pre-roll ring buffer (the audio captured in the few hundred
        # ms BEFORE the VAD fired and we entered LISTENING) to the freshly
        # opened stream so the leading edge of speech reaches Parakeet. This
        # preserves the original intent of PREROLL_MAX_SECONDS without gating
        # the rest of the stream behind speaker verification.
        if self.stt_stream:
            if utterance_start.size:
                try:
                    await self._feed_stt_stream(utterance_start)
                except Exception:
                    # _feed_stt_stream already logs and closes the stream on
                    # failure; nothing more to do here.
                    pass
        self.silence_chunks = 0
        self.speech_chunks = 0
        self.interrupted = False
        self.agent_output_started = False
        logger.info(
            "Listening started: pre_roll_ms=%d initial_rms=%.5f",
            int(self.utterance_preroll_samples * 1000 / SAMPLE_RATE),
            float(np.sqrt(np.mean(initial_samples ** 2))) if initial_samples.size else 0.0,
        )
        await self.set_state(State.LISTENING)

    async def _start_processing(self):
        """STT → inject transcript via context.communicate()."""
        await self.set_state(State.PROCESSING)
        self.accepting_tts = False
        self.agent_output_started = False
        self.sent_audio_samples = 0

        verify_result: dict | None = None
        try:
            verify_result = await self._verify_speaker_audio(self.audio_buffer.copy(), "utterance")
            if not verify_result.get("accepted"):
                logger.info(
                    "Speaker rejected for profile %s score=%s threshold=%s",
                    verify_result.get("profile"),
                    verify_result.get("score"),
                    verify_result.get("threshold"),
                )
                # Verification rejected: discard the held-back pre-roll along
                # with the rest of the rejected utterance.
                self._reset_preroll()
                await self.set_state(State.IDLE)
                self._close_stt_stream()
                return
        except Exception as exc:
            logger.warning("Speaker verification failed: %s", exc)
            self._reset_preroll()
            await self.send_json({"type": "error", "message": f"speaker verification failed: {exc}"})
            await self.set_state(State.IDLE)
            self._close_stt_stream()
            return

        # Verification committed. The streaming STT session was already opened
        # at LISTENING start (see _start_listening) and has been receiving
        # audio incrementally including the pre-roll ring buffer. We do NOT
        # re-open or re-feed here — the stream already has the left context.
        # The preroll_released gate has been removed; streaming STT is no
        # longer blocked behind speaker verification.
        preroll = self._take_preroll()
        if preroll.size:
            # Prepend the pre-roll to the buffered audio so the batch fallback
            # path (if the stream is unavailable) still has the leading edge.
            # In the normal streaming path this audio was already fed live.
            self.audio_buffer = np.concatenate([preroll, self.audio_buffer])

        t0 = asyncio.get_running_loop().time()
        transcript = await self._final_transcript()
        stt_time = asyncio.get_running_loop().time() - t0
        logger.info(
            "STT: %.2fs audio=%.2fs pre_roll=%.2fs -> %r",
            stt_time,
            len(self.audio_buffer) / SAMPLE_RATE,
            self.utterance_preroll_samples / SAMPLE_RATE,
            transcript,
        )

        if not transcript:
            await self.send_json({"type": "transcript", "text": ""})
            await self.set_state(State.IDLE)
            return

        await self.send_json({"type": "transcript", "text": transcript})

        # Inject into main agent context (key integration point)
        injected = False
        if self.context:
            try:
                # Store voice_session reference so response stream extensions
                # can route TTS audio back to this WebSocket.
                self._set_voice_context(transcript, verify_result)
                self.accepting_tts = True
                self.agent_output_started = False
                agent_message = _config.format_transcript_for_agent(transcript)
                from usr.plugins.unified_voice.helpers.conversation import (
                    deliver_transcript,
                )

                deliver_transcript(self.context, agent_message)
                injected = True
                logger.info("Injected transcript into agent context")
            except Exception as e:
                self.accepting_tts = False
                logger.error("Failed to inject transcript: %s", e)
                # Fallback: send error to client
                await self.send_json({"type": "error", "message": "context injection failed"})

        if not injected:
            self.accepting_tts = False
            await self.set_state(State.IDLE)
            return

        # Wait for response_stream_chunk extension to populate sentence_buffer
        # and trigger TTS via the extension hook
        await self.set_state(State.SPEAKING)

    def _synthesize_chunk(self, text: str) -> tuple[bytes, int, str]:
        cfg = _config.get_config()
        return _tts_runtime.synthesize_to_pcm16(text, cfg)

    async def _speak_chunk(self, text: str, turn_key: str = ""):
        """Synthesize and send one queued text chunk.

        Uses PocketTTS streaming via the worker subprocess when available.
        The first audio chunk reaches the browser as soon as the model
        finishes decoding ~24 ms of audio (typically well under a second
        from the moment the LLM finishes a sentence), giving a snappier
        first-byte latency than the old "synthesize the whole sentence,
        then send" path.
        """
        if self.interrupted or not text.strip():
            return

        self.tts_chunk_seq += 1
        chunk_id = self.tts_chunk_seq
        generation = self.voice_generation
        self.pending_spoken_chunks[chunk_id] = text
        self.delivery.start(chunk_id, generation, text, turn_key)

        await self.send_json(
            {
                "type": "llm_text",
                "text": text,
                "chunk_id": chunk_id,
                "generation": generation,
            }
        )

        cfg = _config.get_config()
        # PocketTTS is the only backend now; the runtime module exposes
        # both streaming and non-streaming helpers.
        sample_rate = 24000
        self.output_sample_rate = sample_rate

        # Emit audio_start before the first byte so the browser can
        # schedule the AudioContext buffer precisely.
        await self.send_json(
            {
                "type": "audio_start",
                "sample_rate": sample_rate,
                "chunk_id": chunk_id,
                "generation": generation,
            }
        )

        rin_cfg = self._rin_voice_config()
        pacing_ms = int(cfg.get("tts", {}).get("send_pacing_ms") or 0)
        pause_ms = int(
            rin_cfg.get("tts_inter_chunk_pause_ms")
            if rin_cfg.get("tts_inter_chunk_pause_ms") is not None
            else cfg.get("tts", {}).get("inter_chunk_pause_ms") or 0
        )
        frame_ms = int(cfg.get("tts", {}).get("ws_frame_ms") or 80)
        frame_ms = max(20, min(250, frame_ms))
        chunk_size = max(1, int(sample_rate * (frame_ms / 1000))) * 2  # int16 = 2 bytes

        # Run the streaming synth in an executor so the event loop
        # stays free to handle barge-in audio + intervention.
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _producer():
            try:
                for pcm, sr, samples, elapsed in _tts_runtime.synthesize_stream(text, cfg):
                    if self.interrupted or self.closed:
                        return
                    loop.call_soon_threadsafe(queue.put_nowait, ("chunk", pcm))
                loop.call_soon_threadsafe(queue.put_nowait, ("end", None))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))

        producer_task = loop.run_in_executor(None, _producer)
        pending_pcm = bytearray()
        chunk_audio_samples = 0

        async def send_frame(frame: bytes, delivery_audio: bool = True):
            nonlocal chunk_audio_samples
            if not frame or self.interrupted or self.closed:
                return
            await self.send_audio(frame)
            self.sent_audio_samples += len(frame) // 2
            if delivery_audio:
                chunk_audio_samples += len(frame) // 2
            if pacing_ms > 0:
                await asyncio.sleep(pacing_ms / 1000)
            else:
                await asyncio.sleep(0)

        try:
            while True:
                kind, payload = await queue.get()
                if kind == "chunk":
                    pcm = payload
                    if not pcm or self.interrupted:
                        continue
                    self.delivery.append_audio(chunk_id, generation, pcm)
                    pending_pcm.extend(pcm)
                    while len(pending_pcm) >= chunk_size:
                        if self.interrupted or self.closed:
                            break
                        frame = bytes(pending_pcm[:chunk_size])
                        del pending_pcm[:chunk_size]
                        await send_frame(frame)
                elif kind == "end":
                    if pending_pcm and not self.interrupted:
                        await send_frame(bytes(pending_pcm))
                        pending_pcm.clear()
                    if pause_ms > 0 and not self.interrupted:
                        self.delivery.complete(chunk_id, generation, chunk_audio_samples)
                        silence_samples = int(sample_rate * (pause_ms / 1000))
                        silence = b"\x00\x00" * max(0, silence_samples)
                        await send_frame(silence, delivery_audio=False)
                    break
                elif kind == "error":
                    raise payload
        finally:
            # Make sure the producer thread is done (or close on cancel).
            try:
                await producer_task
            except (asyncio.CancelledError, Exception):
                pass

        self.delivery.complete(chunk_id, generation, chunk_audio_samples)
        await self.send_json({
            "type": "audio_end",
            "chunk_id": chunk_id,
            "generation": generation,
            "total_samples": chunk_audio_samples,
        })

    async def speak_sentence(self, sentence: str):
        """Backward-compatible extension entry point."""
        await self.enqueue_tts(sentence)

    async def _finish_speaking(self):
        self.accepting_tts = False
        if self.interrupted:
            return
        if self.sent_audio_samples <= 0:
            await self._complete_playback()
            return
        generation = self.voice_generation
        self.awaiting_playback_finish_generation = generation
        await self.send_json({"type": "audio_drain", "generation": generation})
        self._schedule_playback_finish_fallback(generation)

    def _schedule_playback_finish_fallback(self, generation: int):
        if self.playback_finish_task and not self.playback_finish_task.done():
            self.playback_finish_task.cancel()
        duration = self.sent_audio_samples / max(self.output_sample_rate, 1)
        timeout = max(3.0, min(60.0, duration + 2.0))
        self.playback_finish_task = asyncio.create_task(
            self._playback_finish_fallback(generation, timeout)
        )

    async def _playback_finish_fallback(self, generation: int, timeout: float):
        try:
            await asyncio.sleep(timeout)
            if self.awaiting_playback_finish_generation == generation and not self.interrupted:
                await self._complete_playback()
        except asyncio.CancelledError:
            pass

    async def handle_playback_finished(self, generation: int | str | None):
        try:
            generation = int(generation)
        except (TypeError, ValueError):
            return
        if generation != self.awaiting_playback_finish_generation:
            return
        if self.playback_finish_task and not self.playback_finish_task.done():
            self.playback_finish_task.cancel()
        await self._complete_playback()

    async def _complete_playback(self):
        self.awaiting_playback_finish_generation = None
        self.sent_audio_samples = 0
        self.spoken_chunks = []
        self.pending_spoken_chunks.clear()
        self.played_tts_chunk_ids.clear()
        self.delivery.reset()
        self.stream_turns.clear()
        self.active_stream_key = ""
        if not self.interrupted:
            await self.set_state(State.IDLE)
        self._clear_voice_context()

    async def end_speaking(self):
        """Called when LLM stream completes."""
        await self.enqueue_tts_end()

    async def close(self):
        self.closed = True
        self.accepting_tts = False
        self._close_stt_stream()
        self._clear_tts_buffers()
        self._clear_voice_context()
        await self._clear_tts_queue()
        if self.barge_verify_task and not self.barge_verify_task.done():
            self.barge_verify_task.cancel()
            try:
                await self.barge_verify_task
            except asyncio.CancelledError:
                pass
        if self.barge_classify_task and not self.barge_classify_task.done():
            self.barge_classify_task.cancel()
            try:
                await self.barge_classify_task
            except asyncio.CancelledError:
                pass
        if self.playback_finish_task and not self.playback_finish_task.done():
            self.playback_finish_task.cancel()
        if self.processing_task and not self.processing_task.done():
            self.processing_task.cancel()
            try:
                await self.processing_task
            except asyncio.CancelledError:
                pass
        if self._tts_worker_task and not self._tts_worker_task.done():
            self._tts_worker_task.cancel()
            try:
                await self._tts_worker_task
            except asyncio.CancelledError:
                pass
        if self._prewarm_task and not self._prewarm_task.done():
            self._prewarm_task.cancel()
            try:
                await self._prewarm_task
            except asyncio.CancelledError:
                pass


async def voice_websocket(websocket: WebSocket, context=None):
    """
    Starlette WebSocket endpoint handler.
    Registered at /voice by the plugin's startup route wrapper.
    """
    await websocket.accept()
    context = _resolve_agent_context(websocket, context)
    session = VoiceSession(websocket, agent_context=context)
    session._prewarm_task = asyncio.create_task(session.prewarm_engines())
    session_id = id(session)
    context_key = session_registry.register(session)
    logger.info("Voice session started: %d", session_id)

    await session.send_json({
        "type": "hello",
        "protocol": 2,
        "context_id": context_key,
        "input_sample_rate": SAMPLE_RATE,
        "input_chunk_ms": CHUNK_DURATION_MS,
    })

    # Surface the single offline STT provider immediately on connect.
    try:
        rin_cfg = session._rin_voice_config()
        provider_id = str(getattr(session.stt, "provider_id", "parakeet"))
        try:
            from usr.plugins.unified_voice.helpers.stt_providers import provider_label
        except Exception:
            provider_label = None  # type: ignore[assignment]
        if provider_label is not None:
            label = provider_label(provider_id)
        else:
            label = "Local Parakeet" if not getattr(session.stt, "display_name", None) else str(getattr(session.stt, "display_name"))
        await session.send_json({
            "type": "stt_provider",
            "provider": provider_id,
            "label": label,
            "streaming": bool(getattr(session.stt, "supports_streaming", False)),
        })
    except Exception as exc:
        logger.debug("Could not emit stt_provider frame: %s", exc)

    try:
        await session.set_state(State.IDLE)
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if "bytes" in message and message["bytes"] is not None:
                await session.handle_audio_chunk(message["bytes"])
            elif "text" in message and message["text"] is not None:
                # Control messages (future: /voice on/off, enrollment, etc.)
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "ping":
                        await session.send_json({"type": "pong"})
                    elif data.get("type") == "client_audio_config":
                        logger.info(
                            "Client audio: mobile=%s context_rate=%s capture=%s",
                            bool(data.get("mobile")),
                            data.get("audio_context_rate"),
                            data.get("capture") if isinstance(data.get("capture"), dict) else {},
                        )
                    elif data.get("type") == "stop":
                        await session.interrupt_speaking(record_interruption=False)
                        await session.set_state(State.IDLE)
                    elif data.get("type") == "interrupt":
                        await session.interrupt_speaking(record_interruption=True)
                        await session.set_state(State.IDLE)
                    elif data.get("type") == "audio_playback_started":
                        session.mark_playback_started(data.get("chunk_id"), data.get("generation"))
                    elif data.get("type") == "audio_progress":
                        session.mark_playback_progress(
                            data.get("chunk_id"),
                            data.get("generation"),
                            data.get("played_samples"),
                        )
                    elif data.get("type") == "audio_checkpoint":
                        session.acknowledge_playback_checkpoint(
                            data.get("checkpoint_id")
                        )
                    elif data.get("type") == "audio_playback_finished":
                        await session.handle_playback_finished(data.get("generation"))
                    elif data.get("type") in {"client_speech_start", "barge_in_start"}:
                        await session.send_json({"type": "barge_in_armed"})
                    elif data.get("type") in {"client_speech_end", "barge_in_end"}:
                        pass
                except Exception:
                    pass
    except WebSocketDisconnect:
        logger.info("Voice session disconnected: %d", session_id)
    except Exception as e:
        logger.error("Voice session error: %s", e)
        await session.send_json({"type": "error", "message": str(e)})
    finally:
        await session.close()
        session_registry.unregister(session)
        logger.info("Voice session ended: %d", session_id)
