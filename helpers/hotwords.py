"""Hotword file encoding for sherpa-onnx Parakeet TDT v2.

sherpa-onnx's `OfflineRecognizer.from_transducer(hotwords_file=...)` expects
each line of the hotwords file to contain BPE tokens for one phrase, space
separated. e.g.::

    ▁P ers e e v a
    ▁T ail s ca le

The tokens themselves MUST exist in the model's `tokens.txt` — if they don't,
sherpa-onnx logs a warning and skips the line. Parakeet TDT v2's tokenizer is
sentencepiece BPE with the standard `▁` (U+2581) prefix marking word
boundaries. Tokens like `▁p`, `ers`, `▁the`, `<unk>`, `<blk>` etc. are all
single BPE entries in `tokens.txt`.

This module reads a *human-readable* hotwords file (one word or phrase per
line, `#` for comments, optional per-line `=> alias1 | alias2` for fuzzy
matching) and writes a *BPE-encoded* file that sherpa-onnx can consume
directly. Encoding is a greedy longest-match scan over `tokens.txt`.

The encoder is intentionally best-effort: if a subword isn't in the vocab
we fall back to per-character encoding and finally `<unk>`. We never crash
— the recognizer still works, just with reduced hotword biasing for
unencodable words.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

logger = logging.getLogger("unified_voice.hotwords")

_WORD_START = "\u2581"  # ▁

# Default per-line alias separator for the human-readable file.
_ALIAS_SEP_RE = re.compile(r"[=|]")


def _load_tokens(tokens_path: str | Path) -> tuple[set[str], set[str]]:
    """Return (word_start_set, mid_word_set) parsed from `tokens.txt`.

    `tokens.txt` has two columns: `<symbol> <id>`. Tokens with a leading
    ▁ are word-starting; the rest (excluding `<unk>`/`<blk>`) are
    mid-word subwords.
    """
    word_start: set[str] = set()
    mid_word: set[str] = set()
    with open(tokens_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split()
            if len(parts) < 2:
                continue
            symbol = parts[0]
            if symbol in {"<unk>", "<blk>"}:
                continue
            if symbol.startswith(_WORD_START):
                word_start.add(symbol)
            else:
                mid_word.add(symbol)
    return word_start, mid_word


def encode_word(
    word: str,
    word_start: set[str],
    mid_word: set[str],
    sorted_starts: list[str],
    sorted_mids: list[str],
) -> list[str]:
    """Greedy longest-match BPE encoding of a single word."""
    text = word.strip()
    if not text:
        return []

    tokens: list[str] = []
    i = 0

    # First chunk: word-start prefix (▁X...) if any of the ▁ tokens matches.
    matched = False
    for tok in sorted_starts:
        # Compare raw (no extra ▁ prefix); tokens.txt entries already
        # include the ▁ prefix in their symbol.
        candidate = tok[len(_WORD_START):] if tok.startswith(_WORD_START) else tok
        if text.startswith(candidate) and len(candidate) > 0:
            tokens.append(tok)
            i = len(candidate)
            matched = True
            break
    if not matched:
        # No word-start prefix matched — try mid-word at position 0.
        for tok in sorted_mids:
            if text.startswith(tok):
                tokens.append(tok)
                i = len(tok)
                matched = True
                break
    if not matched:
        # Single-character fallback so we always emit something.
        ch = text[0]
        one = _WORD_START + ch
        if one in word_start:
            tokens.append(one)
            i = 1
        elif ch in mid_word:
            tokens.append(ch)
            i = 1
        else:
            tokens.append("<unk>")
            i = 1

    # Continue with mid-word tokens.
    while i < len(text):
        matched = False
        for tok in sorted_mids:
            if text.startswith(tok, i):
                tokens.append(tok)
                i += len(tok)
                matched = True
                break
        if matched:
            continue
        # Single-character fallback.
        ch = text[i]
        if ch in mid_word:
            tokens.append(ch)
            i += 1
        else:
            tokens.append("<unk>")
            i += 1
    return tokens


def encode_phrase(
    phrase: str,
    word_start: set[str],
    mid_word: set[str],
    sorted_starts: list[str],
    sorted_mids: list[str],
) -> list[str]:
    """Encode a multi-word phrase (each word prefixed with ▁)."""
    out: list[str] = []
    for word in phrase.split():
        out.extend(encode_word(word, word_start, mid_word, sorted_starts, sorted_mids))
    return out


def _parse_human_hotwords_line(line: str) -> list[str]:
    """Extract the canonical phrase(s) from a single human-readable line.

    Format::
        phrase              # bare canonical
        phrase = alias1 | alias2   # canonical with fuzzy aliases
        phrase => alias1, alias2    # same shape, alternative separator

    `#` comments and blank lines return [].
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return []
    if "#" in line:
        line = line.split("#", 1)[0].strip()
    if not line:
        return []
    if "=>" in line:
        canonical, aliases = line.split("=>", 1)
    elif "=" in line:
        canonical, aliases = line.split("=", 1)
    else:
        canonical, aliases = line, ""
    canonical = canonical.strip()
    phrases = [canonical] if canonical else []
    for piece in _ALIAS_SEP_RE.split(aliases or ""):
        piece = piece.strip()
        if piece:
            phrases.append(piece)
    return phrases


def read_human_hotwords(path: str | Path) -> list[str]:
    """Read the human-readable hotwords file and return a list of phrases."""
    out: list[str] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                phrases = _parse_human_hotwords_line(line)
                out.extend(phrases)
    except FileNotFoundError:
        return []
    # Deduplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for phrase in out:
        if phrase and phrase not in seen:
            seen.add(phrase)
            unique.append(phrase)
    return unique


def encode_hotwords_file(
    human_path: str | Path,
    tokens_path: str | Path,
    encoded_path: str | Path,
) -> int:
    """Encode the human-readable hotwords file into sherpa-onnx's expected
    BPE-tokenized format. Returns the number of lines written.

    The output file is **always** a real file (never a symlink or empty
    placeholder) so the recognizer can safely pass it to sherpa-onnx. If
    the human file is missing or has no phrases, the output file is
    truncated to zero bytes (which still disables hotword biasing cleanly).
    """
    word_start, mid_word = _load_tokens(tokens_path)
    sorted_starts = sorted(word_start, key=len, reverse=True)
    sorted_mids = sorted(mid_word, key=len, reverse=True)

    phrases = read_human_hotwords(human_path)
    Path(encoded_path).parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(encoded_path, "w", encoding="utf-8") as out:
        for phrase in phrases:
            tokens = encode_phrase(phrase, word_start, mid_word, sorted_starts, sorted_mids)
            if not tokens:
                continue
            # Drop trailing <unk> tokens so we don't introduce noise bias.
            while tokens and tokens[-1] == "<unk>":
                tokens.pop()
            if not tokens:
                continue
            out.write(" ".join(tokens))
            out.write("\n")
            written += 1
    logger.info(
        "Encoded %d hotword phrase(s) from %s -> %s",
        written, human_path, encoded_path,
    )
    return written


__all__ = [
    "encode_hotwords_file",
    "encode_phrase",
    "encode_word",
    "read_human_hotwords",
]
