from agent import LoopData
from helpers.extension import Extension
from usr.plugins.unified_voice.helpers import live_bridge, text_processing


class LiveCallFlush(Extension):
    async def execute(self, loop_data: LoopData | None = None, **kwargs):
        del kwargs
        if not self.agent or self.agent.number != 0:
            return
        session = live_bridge.resolve(self.agent, loop_data)
        if session is None:
            return
        leftover = live_bridge.clear(self.agent)
        final = text_processing.flush_final_chunk(leftover, {})
        if final.strip():
            await session.enqueue_tts(final, live_bridge.turn_key(loop_data))
