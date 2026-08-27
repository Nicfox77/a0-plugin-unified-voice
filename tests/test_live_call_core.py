from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np

from usr.plugins.unified_voice.helpers.delivery import (
    DeliveryLedger,
    aligned_word_prefix,
    resolve_heard_turns,
    text_prefix,
)
from usr.plugins.unified_voice.helpers.interruption import Decision, classify
from usr.plugins.unified_voice.helpers.vad import VoiceActivityDetector, update_start_evidence
from usr.plugins.unified_voice.helpers import config, runtime_config, session_registry
from usr.plugins.unified_voice.api.voice_ws import VoiceSession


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


def test_clean_pcm_transcript_aligns_to_exact_source_word():
    assert aligned_word_prefix(
        "The database migration is ready to begin.",
        "The database migration is.",
    ) == "The database migration is"


def test_partial_pcm_uses_asr_word_alignment_before_fraction_fallback():
    ledger = DeliveryLedger()
    ledger.start(1, 9, "The database migration is ready to begin.", "turn-1")
    ledger.append_audio(1, 9, b"\x01\x00" * 8000)
    ledger.complete(1, 9, 8000)
    ledger.progress(1, 9, 4300)

    heard, evidence = resolve_heard_turns(
        ledger.take_generation(9),
        lambda _audio, sample_rate: (
            "The database migration is." if sample_rate == 24000 else ""
        ),
    )

    assert heard == {"turn-1": "The database migration is"}
    assert evidence[0]["alignment_method"] == "pcm_asr_alignment"
    assert evidence[0]["played_samples"] == 4300


def test_voice_session_tracks_reasoning_response_and_history_per_iteration():
    session = VoiceSession.__new__(VoiceSession)
    session.stream_turns = {}
    session.active_stream_key = ""
    session.begin_stream_turn("generation:loop:2", 2)
    session.record_stream_reasoning("generation:loop:2", "Check the lock first.")
    session.record_stream_response(
        "generation:loop:2",
        "I am checking it now.",
        SimpleNamespace(params_temporary={}),
    )
    session.record_stream_log(
        "generation:loop:2",
        SimpleNamespace(params_temporary={"log_item_generating": SimpleNamespace(no=12)}),
    )
    session.complete_stream_turn("generation:loop:2")
    session.bind_stream_history("generation:loop:2", "assistant-2")

    turn = session._take_stream_turns()[0]
    assert turn["reasoning"] == "Check the lock first."
    assert turn["response"] == "I am checking it now."
    assert turn["stream_complete"] is True
    assert turn["history_id"] == "assistant-2"
    assert turn["log_no"] == 12
    assert session.stream_turns == {}


def test_playback_checkpoint_acknowledges_only_current_request():
    session = VoiceSession.__new__(VoiceSession)
    session.pending_playback_checkpoint = 4
    session.playback_checkpoint_event = asyncio.Event()

    session.acknowledge_playback_checkpoint(3)
    assert session.playback_checkpoint_event.is_set() is False
    session.acknowledge_playback_checkpoint("4")
    assert session.playback_checkpoint_event.is_set() is True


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


def test_live_call_guidance_covers_asr_ambiguity_and_structured_output():
    guidance = config.get_voice_extras_message()
    assert "ask one concise clarification question" in guidance
    assert "table, chart, checklist" in guidance
    assert "synthesized and played as audio" in guidance
    assert "first native tool call with one brief spoken acknowledgement" in guidance
    assert "do not narrate routine tool use" in guidance
    assert "plain spoken response and no tool call" in guidance
