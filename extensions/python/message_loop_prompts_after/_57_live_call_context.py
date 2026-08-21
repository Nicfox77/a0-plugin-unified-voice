from agent import LoopData
from helpers.extension import Extension
from usr.plugins.unified_voice.helpers import config, session_registry


class LiveCallContext(Extension):
    async def execute(self, loop_data: LoopData = LoopData(), **kwargs):
        del kwargs
        if not self.agent or self.agent.number != 0:
            return
        session = session_registry.get(self.agent.context)
        if session is None:
            loop_data.extras_temporary.pop("live_voice_call", None)
            return
        loop_data.extras_temporary["live_voice_call"] = config.get_voice_extras_message()
        loop_data.params_temporary["voice_gateway_generation"] = session.voice_generation
