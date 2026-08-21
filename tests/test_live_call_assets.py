from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_live_call_webui_assets_and_extensions_are_packaged():
    required = (
        "webui/live-call-store.js",
        "webui/audio-input-processor.js",
        "webui/audio-output-processor.js",
        "webui/live-call.css",
        "helpers/neural_vad.py",
        "extensions/python/startup_migration/_34_prewarm_silero_vad.py",
        "extensions/webui/page-head/runtime.html",
        "extensions/webui/chat-input-bottom-actions-end/live-call.html",
    )
    for relative in required:
        assert (ROOT / relative).is_file(), relative


def test_browser_capture_enables_echo_control_and_progress_protocol():
    source = (ROOT / "webui/live-call-store.js").read_text(encoding="utf-8")
    assert "echoCancellation: true" in source
    assert "noiseSuppression: true" in source
    assert "autoGainControl: true" in source
    assert "sampleRate: 24000" in source
    assert 'type: "audio_progress"' in source
    assert 'case "audio_duck"' in source
    assert 'case "audio_resume"' in source
