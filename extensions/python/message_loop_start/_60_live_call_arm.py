from agent import LoopData
from helpers.extension import Extension
from usr.plugins.unified_voice.helpers import session_registry


class LiveCallArm(Extension):
    async def execute(self, loop_data: LoopData = LoopData(), **kwargs):
        del kwargs
        if not self.agent or self.agent.number != 0:
            return
        session = session_registry.get(self.agent.context)
        if session is None:
            return
        await session.arm_for_agent_turn("context_turn")
        loop_data.params_temporary["voice_gateway_generation"] = session.voice_generation
