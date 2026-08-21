"""Shared TTS chunking strategy: first sentence, then paragraphs/list items.

Single source of truth used by BOTH audio paths so prosody/flow is identical:
  - Telegram (unified_voice):  chunks -> synthesize -> combine into one file
  - Voice gateway (voice_gateway): chunks -> synthesize -> stream over WebSocket

Rules:
  - The opener is the FIRST SENTENCE if it is substantial (>= OPENER_MIN_CHARS), otherwise
    the FIRST TWO SENTENCES. A long first sentence stands alone; a short / single-word
    opener is extended to two sentences so the first audio chunk is meaningful.
  - After the opener, chunks split on paragraph boundaries and individual list
    items. Continuation lines remain attached to their preceding item.
  - It NEVER splits mid-sentence (sentence/paragraph boundaries only). A pathological
    run-on with no boundary is hard-capped at max_chars, preferring the last sentence
    boundary within the cap.
"""
from __future__ import annotations

import re

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
}

_PARAGRAPH_RE = re.compile(r"\n\s*\n+")
_BLOCK_SPLIT_RE = re.compile(
    # Blank-line (paragraph) boundary ...
    r"\n[ \t]*\n+"
    # ... or a single newline that introduces a new list item. Each bullet /
    # numbered item then becomes its own chunk for natural TTS pauses, while
    # continuation lines (no marker) stay attached to their item.
    r"|\n(?=[ \t]*(?:[-*+]|\d+[.)])\s)"
)


def _is_sentence_boundary(text: str, index: int) -> bool:
    char = text[index]
    if char not in ".!?…":
        return False
    if char == ".":
        prev = text[index - 1] if index > 0 else ""
        nxt = text[index + 1] if index + 1 < len(text) else ""
        if prev.isdigit() and nxt.isdigit():  # decimal: 1.5
            return False
        if prev.isalnum() and nxt.isalnum():  # mid-token / file.py
            return False
        if nxt.isalnum() and (
            index == 0 or text[index - 1].isspace() or text[index - 1] in "([{\"'`"
        ):
            return False
        head = text[:index].rstrip().split()
        token = head[-1].lower().strip("\"'()[]{}") if head else ""
        if token in _ABBREVIATIONS:
            return False
    cursor = index + 1
    while cursor < len(text) and text[cursor] in ".!?…\"'”’)]}":
        cursor += 1
    if cursor >= len(text):
        return True
    return text[cursor].isspace()


def _boundary_end(text: str, index: int) -> int:
    """Index just past the punctuation (and trailing quotes/whitespace) at a boundary."""
    end = index + 1
    n = len(text)
    while end < n and text[end] in ".!?…\"'”’)]}":
        end += 1
    while end < n and text[end].isspace():
        end += 1
    return end


def first_sentence_end(text: str) -> int | None:
    """Index just past the first complete sentence, or None if no sentence end yet."""
    for i in range(len(text)):
        if _is_sentence_boundary(text, i):
            return _boundary_end(text, i)
    return None


OPENER_MIN_CHARS = 20


def _nth_sentence_end(text: str, n: int) -> int | None:
    """Index just past the nth complete sentence, or None if fewer than n found."""
    count = 0
    i = 0
    length = len(text)
    while i < length:
        if _is_sentence_boundary(text, i):
            count += 1
            end = _boundary_end(text, i)
            if count >= n:
                return end
            i = end
            continue
        i += 1
    return None


def _opener_end(buffer: str, min_chars: int) -> int | None:
    """End index for the opener chunk.

    One sentence if that sentence is substantial (>= min_chars); otherwise the first
    two sentences (a short / single-word opener is extended so the first audio chunk is
    meaningful instead of a one-word blip). Returns None if not enough complete sentences
    are available yet.
    """
    first = first_sentence_end(buffer)
    if first is None:
        return None
    if len(buffer[:first].strip()) >= min_chars:
        return first
    return _nth_sentence_end(buffer, 2)


def _last_boundary_within(text: str, limit: int) -> int | None:
    last = None
    for i in range(min(limit, len(text))):
        if _is_sentence_boundary(text, i):
            last = _boundary_end(text, i)
    return last


def extract_chunks(buffer: str, max_chars: int = 700, first_done: bool = False) -> tuple[list[str], str]:
    """Return (chunks_to_speak, remainder_to_buffer).

    - first_done=False: emit the opener (first sentence, or first two if the first is short),
      then paragraph chunks.
    - first_done=True:  emit paragraph chunks over the whole buffer.
    """
    buffer = str(buffer or "")
    if not buffer.strip():
        return [], buffer

    chunks: list[str] = []

    if not first_done:
        cut = _opener_end(buffer, OPENER_MIN_CHARS)
        if cut is None:
            if len(buffer) >= max_chars:
                cut = _last_boundary_within(buffer, max_chars) or max_chars
            else:
                return [], buffer  # wait until enough sentences for the opener
        opener = buffer[:cut].strip()
        if opener:
            chunks.append(opener)
        rest = buffer[cut:]
    else:
        rest = buffer

    # Paragraph / list-item phase: split on blank lines AND on each list-item
    # boundary (a newline that introduces a new bullet / numbered item), so
    # every list item becomes its own chunk for natural TTS pauses. Never splits
    # mid-sentence — a boundary is always a blank line or a list-item start.
    # Only blocks before the final boundary are emitted; the trailing block may
    # still be incomplete (more text streaming in) so it stays buffered, exactly
    # like the previous paragraph-buffering behaviour.
    blocks = _BLOCK_SPLIT_RE.split(rest)
    remainder = blocks[-1]
    for block in blocks[:-1]:
        block = block.strip()
        if block:
            chunks.append(block)

    # Hard-cap a long trailing paragraph that has no closing blank line yet.
    if len(remainder) >= max_chars:
        cut = _last_boundary_within(remainder, max_chars) or max_chars
        piece = remainder[:cut].strip()
        if piece:
            chunks.append(piece)
        remainder = remainder[cut:]

    return chunks, remainder
