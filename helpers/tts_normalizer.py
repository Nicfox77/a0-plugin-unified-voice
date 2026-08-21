"""
TTS Text Normalizer

Transforms agent output for speech synthesis. The agent writes normally
(real file paths, IPs, numbers, formatting) and this module converts
text to TTS-friendly form right before feeding it to PocketTTS.

The original text in Telegram/web UI stays unmodified.
"""
from __future__ import annotations

import re
import logging

logger = logging.getLogger(__name__)


def normalize_for_tts(text: str) -> str:
    """Apply all TTS transformations to text."""
    if not text:
        return text

    # Markdown: strip bold/italic markers
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'~~(.+?)~~', r'\1', text)

    # Inline code: remove backticks
    text = re.sub(r'`([^`]+)`', r'\1', text)

    # Code blocks: remove triple backticks, keep content
    text = re.sub(r'```[a-zA-Z]*\n?', '', text)
    text = re.sub(r'```', '', text)

    # Headers: remove ## and make plain
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

    # Blockquotes: remove >
    text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)

    # Markdown links: [text](url) -> text
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)

    # Bullet points: - or * at start of line -> plain
    text = re.sub(r'^\s*[-*]\s+', '', text, flags=re.MULTILINE)

    # Numbered lists: 1. -> plain
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)

    # Horizontal rules
    text = re.sub(r'^---+$', '', text, flags=re.MULTILINE)

    # URLs: strip protocol, simplify
    text = re.sub(r'https?://([^\s\])]+)', _replace_url, text)

    # IP addresses: replace dots with " dot "
    text = re.sub(r'\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b',
                  r'\1 dot \2 dot \3 dot \4', text)

    # Version numbers: v6.4.4 -> version 6 point 4 point 4
    text = re.sub(r'[vV](\d+)\.(\d+)\.(\d+)', r'version \1 point \2 point \3', text)
    text = re.sub(r'[vV](\d+)\.(\d+)', r'version \1 point \2', text)

    # File extensions: .py -> dot py, .json -> dot json
    text = re.sub(r'\.([a-z]{1,5})\b', r' dot \1', text, flags=re.IGNORECASE)

    # File paths: simplify to filename
    text = re.sub(r'(?<!\w)/([\w\-\.]+/)+', '', text)

    # Commit hashes: truncate to 8 chars
    text = re.sub(r'\b([0-9a-f]{40})\b', lambda m: m.group(1)[:8], text)
    text = re.sub(r'\b([0-9a-f]{8,39})\b', _maybe_hash, text)

    # Underscores: replace with space
    text = text.replace('_', ' ')

    # Pipe character
    text = text.replace('|', ' or ')

    # Ampersand
    text = text.replace('&', ' and ')

    # Arrow symbols
    text = text.replace('->', ' to ')
    text = text.replace('=>', ' to ')

    # Double colons
    text = re.sub(r'::', ' ', text)

    # Slash in non-path context
    text = re.sub(r'(?<!\d)/(?!\d)', ' ', text)

    # Collapse multiple spaces
    text = re.sub(r' {2,}', ' ', text)

    # Collapse multiple newlines to paragraph breaks
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Strip trailing whitespace per line
    text = '\n'.join(line.rstrip() for line in text.split('\n'))

    return text.strip()


def _replace_url(match: re.Match) -> str:
    """Simplify URL for TTS."""
    url = match.group(1)
    # Replace dots in domain
    parts = url.split('/')
    if parts:
        domain = parts[0].replace('.', ' dot ')
        path = ' slash '.join(parts[1:]) if len(parts) > 1 else ''
        return f"{domain}{' slash ' + path if path else ''}"
    return url.replace('.', ' dot ')


def _maybe_hash(match: re.Match) -> str:
    """Only treat as hash if it looks like one (all hex, 8+ chars)."""
    s = match.group(1)
    if len(s) >= 8 and all(c in '0123456789abcdef' for c in s.lower()):
        return s[:8]
    return s
