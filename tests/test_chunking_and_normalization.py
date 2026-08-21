from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chunking = _load("rin_voice_chunking", "unified_voice/helpers/chunking.py")
rin_text = _load("rin_voice_text", "unified_voice/helpers/text_processing.py")
_GATEWAY_TEXT_PATH = ROOT / "voice_gateway/helpers/text_processing.py"
# voice_gateway was removed from the installation; keep parity checks when it
# is present (e.g. comparing against a checkout) and skip otherwise.
gateway_text = (
    _load("gateway_text", "voice_gateway/helpers/text_processing.py")
    if _GATEWAY_TEXT_PATH.is_file()
    else None
)
_modules = [rin_text] if gateway_text is None else [rin_text, gateway_text]


def test_list_items_are_individual_chunks_with_continuations() -> None:
    text = (
        "- First item has enough detail.\n"
        "  This continuation stays attached.\n"
        "- Second item.\n"
        "3) Third item remains buffered."
    )

    chunks, remainder = chunking.extract_chunks(text, first_done=True)

    assert chunks == [
        "- First item has enough detail.\n  This continuation stays attached.",
        "- Second item.",
    ]
    assert remainder == "3) Third item remains buffered."


@pytest.mark.parametrize("module", _modules)
def test_acronyms_and_extensions_are_spoken_letter_by_letter(module) -> None:
    result = module.normalize_for_speech("The STT reads worker.PY and API.json.")
    assert result == "The S T T reads worker dot P Y and A P I dot J S O N."


@pytest.mark.parametrize("module", _modules)
def test_numbers_versions_ips_and_mixed_case_words_are_preserved(module) -> None:
    result = module.normalize_for_speech(
        "Use v2.10.3 at 192.168.1.5; value 3.14; keep OpenAI mixedCase."
    )
    assert "version 2 point 10 point 3" in result
    assert "192 dot 168 dot 1 dot 5" in result
    assert "3 point 14" in result
    assert "OpenAI mixedCase" in result


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("this is a statement", "this is a statement."),
        ("is this a question?", "is this a question?"),
        ("that is surprising!", "that is surprising!"),
        ('she said "done."', 'she said "done."'),
        ("trailing clause,", "trailing clause."),
        ("", ""),
    ],
)
def test_finalized_parakeet_transcripts_have_terminal_punctuation(
    source: str, expected: str
) -> None:
    from usr.plugins.unified_voice.helpers.stt_providers import clean_transcript

    assert clean_transcript(source) == expected
