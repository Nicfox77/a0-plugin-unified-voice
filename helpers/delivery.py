"""Playback delivery ledger used to preserve only assistant speech the user heard."""
from __future__ import annotations

import re
from dataclasses import dataclass


_TOKEN = re.compile(r"\S+\s*")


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


@dataclass
class DeliveryChunk:
    chunk_id: int
    generation: int
    text: str
    total_samples: int = 0
    played_samples: int = 0

    def heard(self) -> str:
        if self.total_samples <= 0:
            return ""
        return text_prefix(self.text, self.played_samples / self.total_samples)


class DeliveryLedger:
    def __init__(self) -> None:
        self._chunks: dict[int, DeliveryChunk] = {}

    def reset(self) -> None:
        self._chunks.clear()

    def start(self, chunk_id: int, generation: int, text: str) -> None:
        self._chunks[chunk_id] = DeliveryChunk(chunk_id, generation, str(text or ""))

    def complete(self, chunk_id: int, generation: int, total_samples: int) -> None:
        chunk = self._chunks.get(chunk_id)
        if chunk and chunk.generation == generation:
            chunk.total_samples = max(0, int(total_samples))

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

    def snapshot(self) -> list[dict]:
        return [vars(chunk).copy() for _, chunk in sorted(self._chunks.items())]
