from agent import LoopData
from helpers.extension import Extension
from usr.plugins.unified_voice.helpers import live_bridge


class TrackVoiceStreamTurn(Extension):
    async def execute(self, loop_data: LoopData = LoopData(), **kwargs):
        del kwargs
        if self.agent and self.agent.number == 0:
            live_bridge.begin_turn(self.agent, loop_data)
