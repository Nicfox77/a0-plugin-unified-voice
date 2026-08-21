from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from usr.plugins.unified_voice.helpers.delivery import DeliveryLedger, text_prefix
from usr.plugins.unified_voice.helpers.interruption import Decision, classify
from usr.plugins.unified_voice.helpers.vad import VoiceActivityDetector, update_start_evidence
from usr.plugins.unified_voice.helpers import runtime_config, session_registry


def test_delivery_ledger_keeps_only_played_word_boundary_prefix():
    ledger = DeliveryLedger()
    ledger.start(1, 7, "The database migration is ready to begin.")
    ledger.complete(1, 7, 8000)
    ledger.progress(1, 7, 4500)
    heard = ledger.heard_text(7)
    assert heard == "The database migration is"
    assert "ready" not in heard


def test_delivery_prefix_completes_near_end():
    assert text_prefix("One two three.", 0) == ""
    assert text_prefix("One two three.", 0.999) == "One two three."


def test_interruption_policy_distinguishes_backchannels_and_commands():
    assert classify("mhm", 280) == Decision.RESUME
    assert classify("yeah", 300) == Decision.RESUME
    assert classify("wait", 180) == Decision.INTERRUPT
    assert classify("actually check power", 360) == Decision.INTERRUPT
    assert classify("", 250) == Decision.RESUME
    assert classify("", 1200, commit_ms=850) == Decision.RESUME
    assert classify("hello", 900, commit_ms=850) == Decision.INTERRUPT


def test_speech_start_evidence_tolerates_short_gaps():
    evidence = 0
    for is_speech in (True, True, True, False, False, True, True, True, True, True, True):
        evidence = update_start_evidence(evidence, is_speech)
    assert evidence == 7


def test_neural_probability_overrides_high_energy_noise():
    class Neural:
        def __init__(self):
            self.values = iter((0.03, 0.8, 0.4, 0.2))

        def process(self, _samples):
            return next(self.values)

        def reset(self):
            pass

    detector = VoiceActivityDetector(neural_enabled=False)
    detector.neural = Neural()
    loud = np.full(640, 0.1, dtype=np.float32)
    assert detector.process_chunk(loud)["is_speech"] is False
    assert detector.process_chunk(loud)["is_speech"] is True
    assert detector.process_chunk(loud)["is_speech"] is True
    assert detector.process_chunk(loud)["is_speech"] is False


def test_runtime_config_normalizes_live_call_controls():
    config = runtime_config.normalize_config({
        "tts_provider": "remote_pockettts",
        "tts_endpoint": "http://pocket:8001/",
        "smart_turn_enabled": True,
        "smart_turn_threshold": 9,
        "barge_in_commit_ms": 10,
        "vad_preroll_ms": 99,
        "vad_speech_probability": 2,
        "vad_negative_probability": 0.99,
    })
    assert config["tts_endpoint"] == "http://pocket:8001"
    assert config["smart_turn_threshold"] == 0.95
    assert config["barge_in_commit_ms"] == 250
    assert config["vad_preroll_ms"] == 250
    assert config["vad_speech_probability"] == 0.95
    assert config["vad_negative_probability"] == 0.9


def test_session_registry_is_context_scoped_and_replaces_old_session():
    class Session:
        pass
    context = SimpleNamespace(id="main")
    first, second = Session(), Session()
    first.context, first.closed, first.superseded = context, False, False
    second.context, second.closed, second.superseded = context, False, False
    session_registry.register(first)
    assert session_registry.get(context) is first
    session_registry.register(second)
    assert first.superseded is True
    assert session_registry.get(context) is second
    session_registry.unregister(second)
    assert session_registry.get(context) is None
