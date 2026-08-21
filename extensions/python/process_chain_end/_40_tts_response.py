"""
TTS Response Extension — process_chain_end

When the agent response is complete and unified_voice streaming was active:
1. Concatenate all PCM chunks with 200ms silence gaps
2. Write a single WAV file
3. Convert to OGG/Opus (Telegram voice format)
4. Add as attachment via the standard Telegram pipeline
5. Handle previous-message deletion

This replaces the Kokoro-based TTS response handler for the streaming path.
The Kokoro handler (_40_tts_response.py in _telegram_integration) still
handles the non-streaming fallback when unified_voice is not active.
"""
from __future__ import annotations

import logging
import os
import uuid
import importlib.util
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from agent import LoopData
from helpers.extension import Extension
from helpers.print_style import PrintStyle
from helpers import files, plugins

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

try:
    from usr.plugins._telegram_integration.helpers.constants import (
        CTX_TG_BOT,
        CTX_TG_CHAT_ID,
        CTX_TG_ATTACHMENTS,
        DOWNLOAD_FOLDER,
    )
    _TG_AVAILABLE = True
except ImportError:
    _TG_AVAILABLE = False

logger = logging.getLogger("unified_voice.response")

# Must match _05_streaming_tts.py
CTX_RIN_TTS_ACTIVE = "_rin_voice_active"
CTX_RIN_TTS_PCM = "_rin_voice_pcm_chunks"
CTX_RIN_TTS_FAIL = "_rin_voice_failed"
CTX_RIN_TTS_BUFFER = "_rin_voice_text_buffer"

CTX_TTS_PENDING_COUNT = "_tg_tts_pending_attachment_count"


@asynccontextmanager
async def _temp_bot(token: str):
    from aiogram import Bot
    bot = Bot(token=token)
    try:
        yield bot
    finally:
        try:
            await bot.session.close()
        except Exception:
            pass


class TtsResponse(Extension):

    async def execute(self, loop_data: LoopData = LoopData(), **kwargs):
        if not self.agent or self.agent.number != 0:
            return

        if not _TG_AVAILABLE:
            return

        context = self.agent.context
        if not context.data.get(CTX_TG_BOT):
            return

        # Only proceed if unified_voice streaming was active
        rin_tts_active = context.data.get(CTX_RIN_TTS_ACTIVE, False)
        if not rin_tts_active:
            return

        # If streaming failed, clean up and let the Kokoro fallback handle it
        rin_tts_failed = context.data.get(CTX_RIN_TTS_FAIL, False)
        if rin_tts_failed:
            self._cleanup(context)
            return

        pcm_chunks = context.data.get(CTX_RIN_TTS_PCM, [])
        if not pcm_chunks:
            PrintStyle(font_color="yellow", padding=True).print(
                "unified_voice: no PCM chunks collected, skipping"
            )
            self._cleanup(context)
            return

        config = plugins.get_plugin_config("unified_voice", agent=self.agent) or {}
        chat_id = context.data.get(CTX_TG_CHAT_ID)
        if not chat_id:
            self._cleanup(context)
            return
        chat_id_int = int(chat_id)

        # Load audio management settings from telegram config
        tg_config = plugins.get_plugin_config("_telegram_integration", agent=self.agent) or {}
        audio_cleanup_enabled = tg_config.get('audio_cleanup', True)
        delete_enabled = tg_config.get('delete_previous_tts_audio', True) if audio_cleanup_enabled else False

        PrintStyle(font_color="cyan", padding=True).print(
            f"unified_voice: concatenating {len(pcm_chunks)} streaming chunks"
        )

        # STEP 1: Delete previous TTS audio messages
        if delete_enabled:
            await self._delete_previous_messages(context, chat_id_int)

        # STEP 2: Concatenate PCM chunks with silence gaps
        _audio = _load_helper("audio_convert")
        concatenate_pcm = _audio.concatenate_pcm
        pcm_to_wav_file = _audio.pcm_to_wav_file
        convert_wav_to_voice = _audio.convert_wav_to_voice

        sample_rate = 24000  # PocketTTS always outputs 24kHz
        inter_pause_ms = int(config.get("tts_inter_chunk_pause_ms", 200))

        combined_pcm = concatenate_pcm(
            pcm_chunks, silence_ms=inter_pause_ms, sample_rate=sample_rate,
        )

        total_duration = len(combined_pcm) / (2 * sample_rate)
        PrintStyle(font_color="cyan", padding=True).print(
            f"unified_voice: concatenated {len(pcm_chunks)} chunks "
            f"with {inter_pause_ms}ms gaps ({total_duration:.1f}s total)"
        )

        # STEP 3: Write WAV and convert to OGG/Opus
        download_dir = files.get_abs_path(DOWNLOAD_FOLDER)
        os.makedirs(download_dir, exist_ok=True)

        base_name = "tts_rin_" + uuid.uuid4().hex
        wav_path = os.path.join(download_dir, base_name + ".wav")

        if not pcm_to_wav_file(combined_pcm, sample_rate, wav_path):
            PrintStyle.error("unified_voice: WAV write failed")
            self._cleanup(context)
            return

        audio_path = convert_wav_to_voice(wav_path, download_dir, base_name)
        if not audio_path or not os.path.isfile(audio_path):
            PrintStyle.error("unified_voice: OGG/MP3 conversion failed")
            self._cleanup(context)
            return

        # Clean up intermediate WAV if we got a different format
        if audio_path != wav_path:
            try:
                os.remove(wav_path)
            except OSError:
                pass

        # STEP 4: Add as attachment
        docker_path = files.get_abs_path_dockerized(audio_path)
        attachments = context.data.get(CTX_TG_ATTACHMENTS)
        if not isinstance(attachments, list):
            attachments = []
            context.data[CTX_TG_ATTACHMENTS] = attachments

        attachments.append(docker_path)
        context.data[CTX_TTS_PENDING_COUNT] = (
            context.data.get(CTX_TTS_PENDING_COUNT, 0) + 1
        )

        PrintStyle(font_color="cyan", padding=True).print(
            f"unified_voice: added voice message ({total_duration:.1f}s, "
            f"{len(pcm_chunks)} chunks)"
        )

        # STEP 5: Cleanup streaming state
        self._cleanup(context)

    async def _delete_previous_messages(self, context, chat_id_int: int):
        """Delete previous TTS audio messages."""
        prev_ids = None
        try:
            from usr.plugins._telegram_integration.helpers.tts_msg_ids import get_last_tts_msg_ids
            prev_ids = get_last_tts_msg_ids(chat_id_int)
        except Exception:
            pass

        if not prev_ids:
            return

        bot_name = context.data.get(CTX_TG_BOT)
        if not bot_name:
            return

        try:
            from usr.plugins._telegram_integration.helpers.bot_manager import get_bot
            instance = get_bot(bot_name)
            if instance:
                async with _temp_bot(instance.bot.token) as bot:
                    for msg_id in prev_ids:
                        try:
                            await bot.delete_message(chat_id=chat_id_int, message_id=msg_id)
                        except Exception:
                            pass
                from usr.plugins._telegram_integration.helpers.tts_msg_ids import clear_last_tts_msg_ids
                clear_last_tts_msg_ids(chat_id_int)
        except Exception:
            pass

    def _cleanup(self, context):
        """Remove all unified_voice streaming context keys."""
        for key in (
            CTX_RIN_TTS_ACTIVE,
            CTX_RIN_TTS_PCM,
            CTX_RIN_TTS_FAIL,
            CTX_RIN_TTS_BUFFER,
            "_rin_voice_first_chunk_done",
            "_rin_voice_config",
        ):
            context.data.pop(key, None)
