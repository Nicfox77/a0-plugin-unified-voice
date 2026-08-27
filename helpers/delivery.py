"""Playback delivery ledger used to preserve only assistant speech the user heard."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Callable

import numpy as np


_TOKEN = re.compile(r"\S+\s*")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


def text_prefix(text: str, fraction: float) -> str:
    """Return a word-boundary prefix proportional to delivered audio."""
    text = str(text or "").strip()
    if not text or fraction <= 0:
        return ""
    if fraction >= 0.995:
        return text
    tokens = list(_TOKEN.finditer(text))
    if not tokens:
        return ""
    target = max(1, round(len(tokens) * max(0.0, min(1.0, fraction))))
    return text[: tokens[min(target, len(tokens)) - 1].end()].rstrip()


def aligned_word_prefix(source: str, transcript: str) -> str:
    """Map a clean-audio transcript back to the last matching source word."""

    source_matches = list(_WORD.finditer(str(source or "")))
    heard_matches = list(_WORD.finditer(str(transcript or "")))
    if not source_matches or not heard_matches:
        return ""
    source_words = [match.group(0).casefold() for match in source_matches]
    heard_words = [match.group(0).casefold() for match in heard_matches]
    matcher = SequenceMatcher(None, source_words, heard_words, autojunk=False)
    aligned: list[tuple[int, int]] = []
    for block in matcher.get_matching_blocks():
        aligned.extend((block.a + offset, block.b + offset) for offset in range(block.size))
    if not aligned:
        return ""

    # Require the alignment to reach the final recognized word. This prevents
    # a hallucinated ASR suffix from advancing the source boundary.
    final_heard = len(heard_words) - 1
    candidates = [source_index for source_index, heard_index in aligned if heard_index == final_heard]
    if not candidates:
        return ""
    end = source_matches[max(candidates)].end()
    return str(source or "")[:end].rstrip()


@dataclass
class DeliveryChunk:
    chunk_id: int
    generation: int
    text: str
    turn_key: str = ""
    total_samples: int = 0
    played_samples: int = 0
    synthesis_complete: bool = False
    pcm: bytearray = field(default_factory=bytearray, repr=False)

    def heard(self) -> str:
        if self.total_samples <= 0:
            return ""
        return text_prefix(self.text, self.played_samples / self.total_samples)


class DeliveryLedger:
    def __init__(self) -> None:
        self._chunks: dict[int, DeliveryChunk] = {}

    def reset(self) -> None:
        self._chunks.clear()

    def start(
        self,
        chunk_id: int,
        generation: int,
        text: str,
        turn_key: str = "",
    ) -> None:
        self._chunks[chunk_id] = DeliveryChunk(
            chunk_id,
            generation,
            str(text or ""),
            str(turn_key or ""),
        )

    def append_audio(self, chunk_id: int, generation: int, pcm: bytes) -> None:
        chunk = self._chunks.get(chunk_id)
        if chunk and chunk.generation == generation and pcm:
            chunk.pcm.extend(pcm)

    def complete(self, chunk_id: int, generation: int, total_samples: int) -> None:
        chunk = self._chunks.get(chunk_id)
        if chunk and chunk.generation == generation:
            chunk.total_samples = max(0, int(total_samples))
            chunk.synthesis_complete = True

    def progress(self, chunk_id: int, generation: int, played_samples: int) -> None:
        chunk = self._chunks.get(chunk_id)
        if chunk and chunk.generation == generation:
            chunk.played_samples = max(chunk.played_samples, max(0, int(played_samples)))

    def heard_text(self, generation: int) -> str:
        heard = [
            chunk.heard()
            for _, chunk in sorted(self._chunks.items())
            if chunk.generation == generation and chunk.heard()
        ]
        return " ".join(heard).strip()

    def take_generation(self, generation: int) -> list[DeliveryChunk]:
        chunks = [
            chunk
            for _, chunk in sorted(self._chunks.items())
            if chunk.generation == generation
        ]
        for chunk in chunks:
            self._chunks.pop(chunk.chunk_id, None)
        return chunks

    def snapshot(self) -> list[dict]:
        return [
            {
                "chunk_id": chunk.chunk_id,
                "generation": chunk.generation,
                "turn_key": chunk.turn_key,
                "text": chunk.text,
                "total_samples": chunk.total_samples,
                "played_samples": chunk.played_samples,
                "synthesis_complete": chunk.synthesis_complete,
            }
            for _, chunk in sorted(self._chunks.items())
        ]


def resolve_heard_turns(
    chunks: list[DeliveryChunk],
    transcribe_pcm: Callable[[np.ndarray, int], str] | None = None,
) -> tuple[dict[str, str], list[dict]]:
    """Resolve played PCM to source-word prefixes grouped by assistant turn."""

    heard_by_turn: dict[str, list[str]] = {}
    evidence: list[dict] = []
    for chunk in chunks:
        played = min(max(0, int(chunk.played_samples)), len(chunk.pcm) // 2)
        total = int(chunk.total_samples or (len(chunk.pcm) // 2))
        heard = ""
        method = "none"
        transcript = ""
        if played > 0 and total > 0 and chunk.synthesis_complete and played >= total:
            heard = chunk.text.strip()
            method = "complete_chunk"
        elif played > 0 and chunk.pcm and transcribe_pcm is not None:
            audio = np.frombuffer(bytes(chunk.pcm[: played * 2]), dtype="<i2").astype(np.float32)
            audio /= 32768.0
            try:
                transcript = str(transcribe_pcm(audio, 24000) or "").strip()
                heard = aligned_word_prefix(chunk.text, transcript)
            except Exception:
                transcript = ""
            if heard:
                method = "pcm_asr_alignment"
        if not heard and played > 0 and total > 0:
            heard = text_prefix(chunk.text, played / total)
            method = "sample_fraction_fallback"
        if heard:
            heard_by_turn.setdefault(chunk.turn_key, []).append(heard)
        evidence.append(
            {
                "chunk_id": chunk.chunk_id,
                "turn_key": chunk.turn_key,
                "text": chunk.text,
                "heard_text": heard,
                "played_samples": played,
                "total_samples": total,
                "synthesis_complete": chunk.synthesis_complete,
                "alignment_method": method,
                "alignment_transcript": transcript,
            }
        )
    return (
        {key: " ".join(parts).strip() for key, parts in heard_by_turn.items()},
        evidence,
    )
