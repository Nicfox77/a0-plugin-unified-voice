from __future__ import annotations

import re
from typing import Any


_FENCE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>()]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DOMAIN_RE = re.compile(
    r"\b(?:[A-Za-z0-9-]+\.)+(?:com|net|org|io|dev|ai|app|co|us|uk|edu|gov|local|text|txt|md|py|js|ts|tsx|jsx|json|yaml|yml|env|ini|toml|sh|bash|zsh|css|html|rs|go|java|cpp|c|h)\b",
    re.IGNORECASE,
)
_DOTFILE_RE = re.compile(r"(?<!\w)\.([A-Za-z][A-Za-z0-9_-]*)")
_DECIMAL_RE = re.compile(r"\b(\d+)\.(\d+)\b")
_PATH_RE = re.compile(r"(?<!\w)(?:~?/|/)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+")
_FILENAME_RE = re.compile(
    r"\b[A-Za-z0-9_-]+\.(?:text|txt|md|py|js|ts|tsx|jsx|json|yaml|yml|env|ini|toml|sh|bash|zsh|css|html|rs|go|java|cpp|c|h)\b",
    re.IGNORECASE,
)
_IDENTIFIER_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")

_IP_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")
_ARROW_RE = re.compile(r"(?:->|=>)")
_DOUBLE_COLON_RE = re.compile(r"::")
_VERSION_RE = re.compile(r"\b[vV](\d+)\.(\d+)\.(\d+)\b")

_FILE_EXTENSIONS = (
    "md|markdown|txt|text|pdf|docx?|xlsx?|pptx?|csv|tsv|json|yaml|yml|xml|"
    "html?|css|scss|less|js|mjs|cjs|jsx|ts|tsx|py|pyc|pyo|rb|php|java|"
    "class|jar|go|rs|swift|kts?|cs|cpp|cc|cxx|c|h|hpp|sql|sh|bash|zsh|"
    "fish|ps1|bat|cmd|exe|app|bin|so|dll|dylib|env|ini|cfg|conf|toml|"
    "lock|log|bak|gz|zip|tar|bz2|7z|rar|png|jpe?g|gif|bmp|webp|ico|svg|"
    "mp[234]|wav|flac|ogg|avi|mov|mkv|ttf|otf|woff2?|pem|crt|key"
)
_FILE_EXT_RE = re.compile(r"\.(" + _FILE_EXTENSIONS + r")\b", re.IGNORECASE)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,5}\b")

_ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "e.g",
    "i.e",
}


def _tts_config(config: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(config, dict):
        tts = config.get("tts")
        if isinstance(tts, dict):
            return tts
    return {}


def _expand_acronym(match: re.Match[str]) -> str:
    """Spell out an all-caps acronym letter by letter: STT -> S T T."""
    return " ".join(match.group(0))


def strip_markdown(text: str) -> str:
    text = _FENCE_RE.sub(" code block omitted ", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _MARKDOWN_LINK_RE.sub(r"\1, \2", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*~]{1,3}", "", text)
    text = re.sub(r"^\s*\|.*\|\s*$", " table row omitted ", text, flags=re.MULTILINE)
    return text


def _speak_symbols(value: str) -> str:
    value = value.strip()
    value = value.replace("://", " colon slash slash ")
    value = value.replace("/", " slash ")
    value = value.replace("\\", " backslash ")
    value = value.replace("_", " underscore ")
    value = re.sub(r"\s*\.\s*", " dot ", value)
    value = re.sub(r"\s*-\s*", " dash ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def normalize_for_speech(text: str) -> str:
    placeholders: list[str] = []

    def hold(value: str) -> str:
        placeholders.append(value)
        return f"<<<VG{len(placeholders) - 1}>>>"

    def replace_url(match: re.Match[str]) -> str:
        return hold(_speak_symbols(match.group(0).rstrip(".,!?;:")))

    def replace_email(match: re.Match[str]) -> str:
        return hold(_speak_symbols(match.group(0).replace("@", " at ")))

    def replace_decimal(match: re.Match[str]) -> str:
        return hold(f"{match.group(1)} point {match.group(2)}")

    def replace_dotfile(match: re.Match[str]) -> str:
        return hold(f"dot {match.group(1)}")

    def replace_file_ext(match: re.Match[str]) -> str:
        ext = match.group(1)
        return hold(" dot " + " ".join(c.upper() for c in ext))

    def replace_domain(match: re.Match[str]) -> str:
        return hold(_speak_symbols(match.group(0)))

    def replace_path(match: re.Match[str]) -> str:
        return hold(_speak_symbols(match.group(0)))

    def replace_filename(match: re.Match[str]) -> str:
        return hold(_speak_symbols(match.group(0)))

    def replace_identifier(match: re.Match[str]) -> str:
        return hold(_speak_symbols(match.group(0)))

    def replace_ip(match: re.Match[str]) -> str:
        return hold(f"{match.group(1)} dot {match.group(2)} dot {match.group(3)} dot {match.group(4)}")

    def replace_version(match: re.Match[str]) -> str:
        return hold(f"version {match.group(1)} point {match.group(2)} point {match.group(3)}")

    text = _URL_RE.sub(replace_url, text)
    text = _EMAIL_RE.sub(replace_email, text)
    text = _IP_RE.sub(replace_ip, text)
    text = _VERSION_RE.sub(replace_version, text)
    text = _DECIMAL_RE.sub(replace_decimal, text)
    text = _FILE_EXT_RE.sub(replace_file_ext, text)
    text = _DOTFILE_RE.sub(replace_dotfile, text)
    text = _PATH_RE.sub(replace_path, text)
    text = _FILENAME_RE.sub(replace_filename, text)
    text = _DOMAIN_RE.sub(replace_domain, text)
    text = _IDENTIFIER_RE.sub(replace_identifier, text)

    for index, value in enumerate(placeholders):
        text = text.replace(f"<<<VG{index}>>>", value)

    # Convert em dashes and en dashes to commas for natural pauses
    # Minimax ignores em dashes; commas create the pause we want
    text = text.replace("—", ", ")
    text = text.replace("–", ", ")
    # Clean up double commas/spaces from replacement
    text = re.sub(r",\s*,", ",", text)
    text = re.sub(r"\s+,", ",", text)

    text = _ACRONYM_RE.sub(_expand_acronym, text)
    text = text.replace("&", " and ")
    text = _ARROW_RE.sub(" to ", text)
    text = _DOUBLE_COLON_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_text_for_tts(text: str, config: dict[str, Any] | None = None) -> str:
    tts = _tts_config(config)
    text = str(text or "")
    if tts.get("strip_markdown", True):
        text = strip_markdown(text)
    if tts.get("normalize_text", True):
        text = normalize_for_speech(text)
    return re.sub(r"\s+", " ", text).strip()


def _is_sentence_boundary(text: str, index: int) -> bool:
    char = text[index]
    if char not in ".!?…":
        return False
    if char == ".":
        prev_char = text[index - 1] if index > 0 else ""
        next_char = text[index + 1] if index + 1 < len(text) else ""

        if prev_char.isdigit() and next_char.isdigit():
            return False
        if prev_char.isalnum() and next_char.isalnum():
            return False
        if next_char.isalnum() and (index == 0 or text[index - 1].isspace() or text[index - 1] in "([{\"'`"):
            return False

        token = text[:index].rstrip().split()[-1].lower().strip("\"'()[]{}") if text[:index].strip() else ""
        if token in _ABBREVIATIONS:
            return False

    cursor = index + 1
    while cursor < len(text) and text[cursor] in ".!?…\"'”’)]}":
        cursor += 1
    if cursor >= len(text):
        return True
    return text[cursor].isspace()


def split_complete_sentences(text: str) -> tuple[list[str], str]:
    sentences: list[str] = []
    start = 0
    index = 0
    while index < len(text):
        if _is_sentence_boundary(text, index):
            end = index + 1
            while end < len(text) and text[end] in ".!?…\"'”’)]}":
                end += 1
            while end < len(text) and text[end].isspace():
                end += 1
            sentence = text[start:end].strip()
            if sentence:
                sentences.append(sentence)
            start = end
            index = end
            continue
        index += 1
    return sentences, text[start:].strip()


def _pack_texts(parts: list[str], max_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if current and len(current) + 1 + len(part) > max_chars:
            chunks.append(current.strip())
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        chunks.append(current.strip())
    return chunks


def _split_long_chunk(text: str, max_chars: int) -> tuple[list[str], str]:
    if len(text) <= max_chars:
        return [], text

    sentences, remainder = split_complete_sentences(text)
    if sentences:
        packed = _pack_texts(sentences, max_chars)
        if packed:
            return packed, remainder

    cut = text.rfind(" ", 0, max_chars)
    if cut < max(40, max_chars // 2):
        cut = max_chars
    return [text[:cut].strip()], text[cut:].strip()


def extract_complete_chunks(buffer: str, config: dict[str, Any] | None = None) -> tuple[list[str], str]:
    tts = _tts_config(config)
    mode = str(tts.get("chunk_mode") or "paragraph")
    first_chunk_chars = int(tts.get("first_chunk_chars") or 220)
    max_chars = int(tts.get("max_chunk_chars") or 700)
    early_sentence_fallback = bool(tts.get("early_sentence_fallback", True))

    buffer = str(buffer or "")
    if not buffer.strip():
        return [], ""

    forced_chunks, remainder = _split_long_chunk(buffer, max_chars)
    if forced_chunks:
        return forced_chunks, remainder

    if mode == "sentence":
        sentences, remainder = split_complete_sentences(buffer)
        return _pack_texts(sentences, max_chars), remainder

    chunks: list[str] = []
    paragraph_remainder = buffer
    while True:
        match = re.search(r"\n\s*\n+", paragraph_remainder)
        if not match:
            break
        paragraph = paragraph_remainder[: match.start()].strip()
        if paragraph:
            chunks.append(paragraph)
        paragraph_remainder = paragraph_remainder[match.end() :]

    if chunks:
        return _pack_texts(chunks, max_chars), paragraph_remainder.strip()

    if early_sentence_fallback and len(buffer.strip()) >= first_chunk_chars:
        sentences, remainder = split_complete_sentences(buffer)
        if sentences:
            return _pack_texts(sentences, max_chars), remainder

    return [], buffer


def flush_final_chunk(buffer: str, config: dict[str, Any] | None = None) -> str:
    return str(buffer or "").strip()
