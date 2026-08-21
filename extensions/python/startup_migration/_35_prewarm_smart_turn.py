import threading

from helpers.extension import Extension


_started = False


class PrewarmSmartTurn(Extension):
    def execute(self, **kwargs):
        del kwargs
        global _started
        if _started:
            return
        from usr.plugins.unified_voice.helpers import runtime_config
        config = runtime_config.get_config()
        if not config.get("smart_turn_enabled") or not config.get("smart_turn_prewarm"):
            return
        _started = True

        def load():
            from usr.plugins.unified_voice.helpers.turn_detection import SmartTurnDetector
            SmartTurnDetector.get().load(download=True)

        threading.Thread(target=load, name="unified-voice-smart-turn", daemon=True).start()
