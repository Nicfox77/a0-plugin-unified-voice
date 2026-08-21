"""
Flush TTS Extension — response_stream_end

When the LLM stream ends, flush any remaining partial sentence in the
text buffer through the PocketTTS worker. The resulting PCM is appended
to the context.data PCM list for process_chain_end to concatenate.
"""
from __future__ import annotations

import logging
import importlib.util
import sys
from pathlib import Path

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

logger = logging.getLogger("unified_voice.flush")

# Must match _05_streaming_tts.py
CTX_RIN_TTS_ACTIVE = "_rin_voice_active"
CTX_RIN_TTS_PCM = "_rin_voice_pcm_chunks"
CTX_RIN_TTS_FAIL = "_rin_voice_failed"
CTX_RIN_TTS_BUFFER = "_rin_voice_text_buffer"
CTX_RIN_TTS_CONFIG = "_rin_voice_config"

MIN_SYNTH_CHARS = 1


class FlushTTS(Extension):

    async def execute(self, loop_data: LoopData | None = None, **kwargs):
        # Only run on root agent
        if not self.agent or self.agent.number != 0:
            return

        context = self.agent.context

        # Only proceed if streaming TTS was active
        if not context.data.get(CTX_RIN_TTS_ACTIVE):
            return

        # If streaming failed, nothing to flush
        if context.data.get(CTX_RIN_TTS_FAIL):
            return

        # Get remaining text in buffer
        buffer = context.data.get(CTX_RIN_TTS_BUFFER, "")
        if not buffer or not buffer.strip():
            logger.debug("unified_voice: flush — no remaining text")
            return

        if len(buffer.strip()) < MIN_SYNTH_CHARS:
            logger.debug(f"unified_voice: flush — remaining text too short ({len(buffer)} chars)")
            return

        config = context.data.get(CTX_RIN_TTS_CONFIG) or {}
        logger.info(f"unified_voice: flushing final partial sentence ({len(buffer)} chars): {buffer[:60]!r}")

        try:
            import asyncio
            _tts = _load_helper("tts_worker")

            def consume():
                pieces, sample_rate = [], 24000
                for pcm, sample_rate, _samples, _elapsed in _tts.synthesize_stream(buffer.strip(), config=config):
                    if pcm:
                        pieces.append(pcm)
                return b"".join(pieces), sample_rate
            pcm, sr = await asyncio.to_thread(consume)
            if pcm and len(pcm) > 0:
                pcm_list = context.data.get(CTX_RIN_TTS_PCM, [])
                pcm_list.append(pcm)
                context.data[CTX_RIN_TTS_PCM] = pcm_list
                logger.info(f"unified_voice: flushed final chunk ({len(pcm)} bytes)")
            else:
                logger.warning("unified_voice: flush produced no audio")
        except Exception as e:
            logger.error(f"unified_voice: flush synthesis failed: {e}")
            # Don't mark as failed — we still have the chunks from streaming

        # Clear the buffer
        context.data[CTX_RIN_TTS_BUFFER] = ""
