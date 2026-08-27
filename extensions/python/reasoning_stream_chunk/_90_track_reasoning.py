from agent import LoopData
from helpers.extension import Extension
from usr.plugins.unified_voice.helpers import live_bridge


class TrackVoiceReasoning(Extension):
    async def execute(self, loop_data: LoopData = LoopData(), stream_data=None, **kwargs):
        del kwargs
        if not self.agent or self.agent.number != 0:
            return
        session = live_bridge.resolve(self.agent, loop_data)
        if session is not None and isinstance(stream_data, dict):
            session.record_stream_reasoning(
                live_bridge.turn_key(loop_data),
                str(stream_data.get("full") or ""),
            )
