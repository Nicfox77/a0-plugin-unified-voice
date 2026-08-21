from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, relative: str):
    module_name = (
        f"usr.plugins.unified_voice.helpers.{name}"
        if relative.startswith("helpers/")
        else name
    )
    spec = importlib.util.spec_from_file_location(module_name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def _stub_runtime(monkeypatch):
    runtime = types.SimpleNamespace(normalize_config=lambda config: config or {}, get_config=lambda: {})
    dictionary = types.SimpleNamespace(read_terms=lambda: [])
    package = types.ModuleType("usr.plugins.unified_voice.helpers")
    package.__path__ = []
    package.runtime_config = runtime
    package.dictionary = dictionary
    monkeypatch.setitem(sys.modules, "usr.plugins.unified_voice.helpers", package)
    monkeypatch.setitem(sys.modules, "usr.plugins.unified_voice.helpers.runtime_config", runtime)


def test_soniox_realtime_uses_current_protocol(monkeypatch):
    _stub_runtime(monkeypatch)
    sent = []
    class Socket:
        def send(self, value): sent.append(value)
        def recv(self): return json.dumps({"tokens": [{"text": "Hello", "is_final": True}], "finished": True})
        def close(self): pass
    sync_client = types.ModuleType("websockets.sync.client")
    sync_client.connect = lambda *args, **kwargs: Socket()
    monkeypatch.setitem(sys.modules, "websockets.sync.client", sync_client)
    module = _load("cloud_stt", "helpers/stt_providers.py")
    provider = module.SonioxSTTProvider({"soniox_api_key": "key", "stt_language": "en"})
    stream = provider.create_stream()
    stream.feed(np.zeros(160, dtype=np.float32))
    assert stream.finalize() == "Hello."
    config = json.loads(sent[0])
    assert config["model"] == "stt-rt-v5"
    assert config["audio_format"] == "pcm_s16le"
    assert config["api_key"] == "key"
    assert sent[-1] == ""


def test_remote_parakeet_stream_uses_binary_pcm_and_final_frame(monkeypatch):
    _stub_runtime(monkeypatch)
    sent = []
    replies = iter([
        json.dumps({"type": "ready", "sample_rate": 16000}),
        json.dumps({"type": "partial", "text": "Hello"}),
        json.dumps({"type": "final", "text": "Hello world"}),
    ])

    class Socket:
        def send(self, value): sent.append(value)
        def recv(self): return next(replies)
        def close(self): pass

    sync_client = types.ModuleType("websockets.sync.client")
    sync_client.connect = lambda *args, **kwargs: Socket()
    monkeypatch.setitem(sys.modules, "websockets.sync.client", sync_client)
    module = _load("remote_parakeet_stt", "helpers/stt_providers.py")
    provider = module.RemoteParakeetSTTProvider(
        {"stt_endpoint": "http://asr.example:8004"}
    )
    stream = provider.create_stream()
    assert stream.feed(np.array([0.0, 0.5, -0.5], dtype=np.float32)) == "Hello"
    assert stream.finalize() == "Hello world."
    assert sent[0] == bytes.fromhex("0000ff3f01c0")
    assert json.loads(sent[1]) == {"type": "finish"}
    assert provider.websocket_url == (
        "ws://asr.example:8004/v1/audio/transcriptions/stream"
    )


def test_remote_parakeet_serializes_feed_and_finalize(monkeypatch):
    _stub_runtime(monkeypatch)
    feed_recv_started = threading.Event()
    release_feed_recv = threading.Event()
    sent = []
    replies = iter([
        json.dumps({"type": "ready", "sample_rate": 16000}),
        json.dumps({"type": "partial", "text": "Hello"}),
        json.dumps({"type": "final", "text": "Hello world"}),
    ])

    class Socket:
        def __init__(self):
            self.recv_calls = 0

        def send(self, value):
            sent.append(value)

        def recv(self):
            self.recv_calls += 1
            if self.recv_calls == 2:
                feed_recv_started.set()
                assert release_feed_recv.wait(timeout=2)
            return next(replies)

        def close(self):
            pass

    sync_client = types.ModuleType("websockets.sync.client")
    sync_client.connect = lambda *args, **kwargs: Socket()
    monkeypatch.setitem(sys.modules, "websockets.sync.client", sync_client)
    module = _load("serialized_remote_parakeet", "helpers/stt_providers.py")
    stream = module.RemoteParakeetSTTProvider(
        {"stt_endpoint": "http://asr.example:8004"}
    ).create_stream()

    feed_result = []
    final_result = []
    feed_thread = threading.Thread(
        target=lambda: feed_result.append(stream.feed(np.zeros(160, dtype=np.float32)))
    )
    final_thread = threading.Thread(target=lambda: final_result.append(stream.finalize()))
    feed_thread.start()
    assert feed_recv_started.wait(timeout=2)
    final_thread.start()
    time.sleep(0.05)
    assert len(sent) == 1
    release_feed_recv.set()
    feed_thread.join(timeout=2)
    final_thread.join(timeout=2)

    assert feed_result == ["Hello"]
    assert final_result == ["Hello world."]
    assert json.loads(sent[-1]) == {"type": "finish"}


def test_remote_parakeet_batch_transcription(monkeypatch):
    _stub_runtime(monkeypatch)
    captured = {}

    class Response:
        def raise_for_status(self): pass
        def json(self): return {"text": "remote transcript"}

    fake_httpx = types.ModuleType("httpx")

    def post(url, **kwargs):
        captured.update(url=url, **kwargs)
        return Response()

    fake_httpx.post = post
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    module = _load("remote_parakeet_batch", "helpers/stt_providers.py")
    provider = module.RemoteParakeetSTTProvider(
        {"stt_endpoint": "https://asr.example", "stt_request_timeout_s": 42}
    )
    assert provider.transcribe_pcm(np.zeros(160, dtype=np.float32)) == (
        "remote transcript."
    )
    assert captured["url"] == "https://asr.example/v1/audio/transcriptions/pcm"
    assert captured["json"]["sample_rate"] == 16000
    assert captured["timeout"] == 42


def test_minimax_stream_yields_real_sample_count(monkeypatch):
    _stub_runtime(monkeypatch)
    module = _load("cloud_tts", "helpers/tts_providers.py")
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
        def iter_lines(self):
            yield 'data:' + json.dumps({"data": {"audio": "00010203", "status": 2}, "base_resp": {"status_code": 0}})
    monkeypatch.setattr(module.httpx, "stream", lambda *args, **kwargs: Response())
    backend = module.MinimaxTTSBackend({"minimax_api_key": "key", "tts_minimax_voice_id": "voice"})
    chunks = list(backend.synthesize_stream("hello"))
    assert chunks == [(bytes.fromhex("00010203"), 24000, 2, 0.0)]


def test_minimax_stream_does_not_append_terminal_full_audio(monkeypatch):
    _stub_runtime(monkeypatch)
    module = _load("cloud_tts_terminal", "helpers/tts_providers.py")
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
        def iter_lines(self):
            yield 'data:' + json.dumps({"data": {"audio": "0001", "status": 1}, "base_resp": {"status_code": 0}})
            yield 'data:' + json.dumps({"data": {"audio": "0203", "status": 1}, "base_resp": {"status_code": 0}})
            # Terminal audio is the complete stream (0001 + 0203) repeated.
            yield 'data:' + json.dumps({"data": {"audio": "00010203", "status": 2}, "base_resp": {"status_code": 0}})
    monkeypatch.setattr(module.httpx, "stream", lambda *args, **kwargs: Response())
    backend = module.MinimaxTTSBackend({"minimax_api_key": "key", "tts_minimax_voice_id": "voice"})
    assert b"".join(chunk[0] for chunk in backend.synthesize_stream("hello")) == bytes.fromhex("00010203")
