"""Durable custom vocabulary used to bias offline transcription."""
from __future__ import annotations

import re

from usr.plugins.unified_voice.helpers.paths import DICTIONARY_FILE, ensure_data_dirs


def read_terms() -> list[str]:
    ensure_data_dirs()
    if not DICTIONARY_FILE.exists():
        return []
    seen: set[str] = set()
    result: list[str] = []
    for line in DICTIONARY_FILE.read_text(encoding="utf-8").splitlines():
        term = line.strip()
        if term and not term.startswith("#") and term.casefold() not in seen:
            seen.add(term.casefold())
            result.append(term)
    return result


def write_terms(terms: list[str]) -> list[str]:
    ensure_data_dirs()
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in terms:
        term = str(value or "").strip()
        if not term or "\n" in term or term.casefold() in seen:
            continue
        seen.add(term.casefold())
        cleaned.append(term)
    temporary = DICTIONARY_FILE.with_suffix(".tmp")
    temporary.write_text("".join(f"{term}\n" for term in cleaned), encoding="utf-8")
    temporary.replace(DICTIONARY_FILE)
    return cleaned


def apply_terms(text: str) -> str:
    """Apply canonical/alias entries after Parakeet transcription.

    Lines use ``Canonical = alias one, alias two``; a plain line corrects
    casing when Parakeet already produced the term.
    """
    corrected = str(text or "").strip()
    for line in read_terms():
        if "=>" in line:
            canonical, aliases = line.split("=>", 1)
        elif "=" in line:
            canonical, aliases = line.split("=", 1)
        else:
            canonical, aliases = line, line
        canonical = canonical.strip()
        for alias in sorted(
            {part.strip() for part in re.split(r"[,|]", aliases) if part.strip()},
            key=len,
            reverse=True,
        ):
            pattern = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
            corrected = pattern.sub(canonical, corrected)
    return re.sub(r"\s+", " ", corrected).strip()
