import logging

from agent import LoopData
from helpers.extension import Extension
from usr.plugins.unified_voice.helpers import chunking, live_bridge, runtime_config


logger = logging.getLogger("unified_voice.live_tts")


class LiveCallTTS(Extension):
    async def execute(self, loop_data: LoopData | None = None, stream_data=None, text="", **kwargs):
        del kwargs
        if not self.agent or self.agent.number != 0:
            return
        session = live_bridge.resolve(self.agent, loop_data)
        if session is None:
            return
        value = (stream_data or {}).get("chunk", "") if isinstance(stream_data, dict) else ""
        value = value or text or ""
        if not value:
            return
        session_key = live_bridge.key(self.agent)
        buffers = live_bridge.buffers(self.agent)
        buffer = buffers.get(session_key, "") + value
        cfg = runtime_config.get_config(agent=self.agent)
        chunks, remainder = chunking.extract_chunks(
            buffer,
            int(cfg.get("tts_max_chunk_chars") or 700),
            bool(live_bridge.first_done(self.agent).get(session_key)),
        )
        if chunks:
            live_bridge.first_done(self.agent)[session_key] = True
        buffers[session_key] = remainder
        for item in chunks:
            if item.strip():
                await session.enqueue_tts(item, live_bridge.turn_key(loop_data))
