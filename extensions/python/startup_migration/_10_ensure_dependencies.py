"""Self-heal framework-runtime dependencies after stock container recreation.

Mirrors the chat_history/hindsight_memory startup_migration call sites: ask
this plugin's own hook to reinstall requirements.txt into the shared
framework runtime (sys.executable) when its modules go missing, e.g. after
an image rebuild resets the venv. FastOK on every normal boot. The managed
speech worker runtime is separate and handled by _32_managed_runtime.py.
"""

from helpers.extension import Extension
from helpers.print_style import PrintStyle


class EnsureDependencies(Extension):
    def execute(self, **kwargs):
        del kwargs
        try:
            from helpers.plugins import call_plugin_hook

            result = call_plugin_hook(
                "unified_voice", "ensure_dependencies", raise_on_error=False
            )
            if isinstance(result, dict) and not result.get("ok", True):
                raise RuntimeError(
                    result.get("error") or "dependency installation failed"
                )
        except Exception as exc:  # noqa: BLE001
            PrintStyle.warning(f"unified_voice: dependency self-heal failed: {exc}")
