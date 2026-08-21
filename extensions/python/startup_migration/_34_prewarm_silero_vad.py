from helpers.extension import Extension
from helpers.print_style import PrintStyle


class PrewarmSileroVad(Extension):
    def execute(self, **kwargs):
        del kwargs
        try:
            from usr.plugins.unified_voice.helpers import neural_vad, runtime_config

            if not runtime_config.get_config().get("vad_neural_enabled", True):
                return
            if neural_vad.load(download=True) is None:
                raise RuntimeError(neural_vad.status().get("error") or "model unavailable")
            PrintStyle.info("unified_voice: Silero VAD ready")
        except Exception as exc:
            PrintStyle.warning(
                "unified_voice: Silero VAD unavailable; energy fallback remains active:",
                exc,
            )
