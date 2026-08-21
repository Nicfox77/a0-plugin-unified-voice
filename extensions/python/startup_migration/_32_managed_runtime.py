from helpers.extension import Extension


class ManagedVoiceRuntime(Extension):
    def execute(self, **kwargs):
        del kwargs
        from usr.plugins.unified_voice.helpers.runtime_manager import ensure_async
        ensure_async()
