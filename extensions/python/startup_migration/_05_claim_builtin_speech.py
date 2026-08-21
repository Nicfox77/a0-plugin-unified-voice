from helpers.extension import Extension
from usr.plugins.unified_voice.hooks import claim_builtin_speech


class ClaimBuiltinSpeech(Extension):
    def execute(self, **kwargs):
        del kwargs
        claim_builtin_speech()
