from agent import LoopData
from helpers.extension import Extension
from usr.plugins.unified_voice.helpers import live_bridge


class BindVoiceReasoningLog(Extension):
    async def execute(self, loop_data: LoopData = LoopData(), **kwargs):
        del kwargs
        if not self.agent or self.agent.number != 0:
            return
        session = live_bridge.resolve(self.agent, loop_data)
        if session is not None:
            session.record_stream_log(live_bridge.turn_key(loop_data), loop_data)
