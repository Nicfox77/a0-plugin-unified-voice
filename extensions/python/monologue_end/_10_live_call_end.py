from agent import LoopData
from helpers.extension import Extension
from usr.plugins.unified_voice.helpers import live_bridge


class LiveCallEnd(Extension):
    async def execute(self, loop_data: LoopData | None = None, **kwargs):
        del kwargs
        if not self.agent or self.agent.number != 0:
            return
        session = live_bridge.resolve(self.agent, loop_data)
        if session is None:
            return
        leftover = live_bridge.clear(self.agent)
        if leftover.strip():
            await session.enqueue_tts(leftover, live_bridge.turn_key(loop_data))
        await session.end_speaking()
