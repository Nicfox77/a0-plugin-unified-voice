from helpers.extension import Extension
from usr.plugins.unified_voice.helpers import live_bridge, session_registry


class BindVoiceStreamHistory(Extension):
    def execute(self, data=None, **kwargs):
        del kwargs
        if not self.agent or self.agent.number != 0 or not isinstance(data, dict):
            return
        session = session_registry.get(self.agent.context)
        if session is None:
            return
        message = data.get("result")
        session.bind_stream_history(
            live_bridge.turn_key(self.agent.loop_data),
            str(getattr(message, "id", "") or ""),
        )
