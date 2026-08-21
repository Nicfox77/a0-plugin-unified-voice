"""
Streaming TTS Extension — response_stream_chunk

Intercepts LLM token chunks during streaming and feeds them to the shared
PocketTTS worker for sentence-level synthesis. PCM chunks are accumulated
in context.data for later concatenation at process_chain_end.

This replaces the Kokoro-based streaming TTS path.
"""
from __future__ import annotations

import re
import logging
import importlib.util
import sys
from pathlib import Path
from typing import Any

from agent import LoopData
from helpers.extension import Extension

PLUGIN_ROOT = Path(__file__).resolve().parents[3]

def _load_helper(name: str):
    module_name = f"rin_voice_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    module_path = PLUGIN_ROOT / "helpers" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load rin_voice helper: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

logger = logging.getLogger("unified_voice.stream")

# Context data keys (must match _20_flush_tts.py and _40_tts_response.py)
CTX_RIN_TTS_ACTIVE = "_rin_voice_active"
CTX_RIN_TTS_PCM = "_rin_voice_pcm_chunks"
CTX_RIN_TTS_FAIL = "_rin_voice_failed"
CTX_RIN_TTS_BUFFER = "_rin_voice_text_buffer"
CTX_RIN_TTS_CONFIG = "_rin_voice_config"
CTX_RIN_TTS_FIRST_DONE = "_rin_voice_first_chunk_done"

# Minimum chunk size to attempt synthesis (avoid tiny fragments)
MIN_SYNTH_CHARS = 1


class StreamingTTS(Extension):

    async def execute(
        self,
        loop_data: LoopData | None = None,
        stream_data: dict | None = None,
        text: str = "",
        **kwargs,
    ):
        # Only run on root agent
        if not self.agent or self.agent.number != 0:
            return

        context = self.agent.context

        # Check if this is a Telegram context
        try:
            from usr.plugins._telegram_integration.helpers.constants import CTX_TG_BOT
            if not context.data.get(CTX_TG_BOT):
                return
        except ImportError:
            return

        # Skip Telegram TTS during an active voice gateway call — the
        # voice gateway handles audio delivery via WebSocket during calls,
        # so generating Telegram audio wastes resources and duplicates work.
        voice_call = context.data.get("voice_gateway_call")
        if isinstance(voice_call, dict) and voice_call.get("active"):
            return

        # Check if TTS is enabled for this chat
        config = self._get_config()
        if not config.get("tts_enabled", True):
            return

        # Check per-chat TTS override
        if not self._is_tts_enabled_for_chat(context, config):
            return

        # Extract text chunk
        chunk_text = ""
        if stream_data and isinstance(stream_data, dict):
            chunk_text = stream_data.get("chunk", "") or ""
        if not chunk_text:
            chunk_text = text or ""
        if not chunk_text:
            return

        # Initialize streaming state if this is the first chunk
        if not context.data.get(CTX_RIN_TTS_ACTIVE):
            context.data[CTX_RIN_TTS_ACTIVE] = True
            context.data[CTX_RIN_TTS_PCM] = []
            context.data[CTX_RIN_TTS_FAIL] = False
            context.data[CTX_RIN_TTS_BUFFER] = ""
            context.data[CTX_RIN_TTS_FIRST_DONE] = False
            context.data[CTX_RIN_TTS_CONFIG] = config
            logger.info("unified_voice: streaming TTS activated")

        # If streaming already failed, don't keep trying
        if context.data.get(CTX_RIN_TTS_FAIL):
            return

        # Accumulate text buffer
        buffer = context.data.get(CTX_RIN_TTS_BUFFER, "") + chunk_text
        max_chunk_chars = int(config.get("tts_max_chunk_chars", 700))
        first_done = bool(context.data.get(CTX_RIN_TTS_FIRST_DONE, False))

        # Shared strategy (identical to voice gateway): opener = first complete
        # sentence, then paragraph chunks. Never splits mid-sentence.
        _chunking = _load_helper("chunking")
        chunks_to_synth, remainder = _chunking.extract_chunks(buffer, max_chunk_chars, first_done)
        if chunks_to_synth:
            context.data[CTX_RIN_TTS_FIRST_DONE] = True

        # Synthesize each chunk, including short openers like "Good." or "Sure."
        for chunk_text in chunks_to_synth:
            if len(chunk_text.strip()) < MIN_SYNTH_CHARS:
                continue
            try:
                chunk_text = self._prepare_text(chunk_text, config)
                pcm, sr = await self._synthesize_chunk(chunk_text, config)
                if pcm and len(pcm) > 0:
                    pcm_list = context.data.get(CTX_RIN_TTS_PCM, [])
                    pcm_list.append(pcm)
                    context.data[CTX_RIN_TTS_PCM] = pcm_list
                    logger.info(f"unified_voice: synthesized chunk ({len(pcm)} bytes, {len(chunk_text)} chars)")
            except Exception as e:
                logger.error(f"unified_voice: synthesis failed: {e}")
                context.data[CTX_RIN_TTS_FAIL] = True
                break

        context.data[CTX_RIN_TTS_BUFFER] = remainder

    def _get_config(self) -> dict[str, Any]:
        try:
            from helpers import plugins
            return plugins.get_plugin_config("unified_voice", agent=self.agent) or {}
        except Exception:
            return {}

    def _is_tts_enabled_for_chat(self, context, config: dict) -> bool:
        """Check per-chat TTS override."""
        per_chat = context.data.get('_tg_tts_enabled')
        if per_chat is not None:
            return bool(per_chat)
        try:
            from usr.plugins._telegram_integration.helpers.tts_state import get_tts_enabled
            from usr.plugins._telegram_integration.helpers.constants import CTX_TG_CHAT_ID
            chat_id = context.data.get(CTX_TG_CHAT_ID)
            if chat_id is not None:
                per_chat = get_tts_enabled(int(chat_id))
                if per_chat is not None:
                    return bool(per_chat)
        except Exception:
            pass
        return config.get("tts_enabled", True)

    def _prepare_text(self, text: str, config: dict) -> str:
        """Apply markdown stripping and speech normalization before TTS."""
        try:
            tp = _load_helper("text_processing")
        except Exception:
            return text
        if config.get("tts_strip_markdown", True) and hasattr(tp, "strip_markdown"):
            text = tp.strip_markdown(text)
        if config.get("tts_normalize_text", True) and hasattr(tp, "normalize_for_speech"):
            text = tp.normalize_for_speech(text)
        return text

    async def _synthesize_chunk(self, text: str, config: dict) -> tuple[bytes, int]:
        """Consume provider audio incrementally while building the Telegram file."""
        import asyncio
        _tts = _load_helper("tts_worker")
        def consume():
            pieces, sample_rate = [], 24000
            for pcm, sample_rate, _samples, _elapsed in _tts.synthesize_stream(text, config=config):
                if pcm:
                    pieces.append(pcm)
            return b"".join(pieces), sample_rate
        return await asyncio.to_thread(consume)
