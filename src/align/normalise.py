"""Phase 2 (Step 2.1): Vowel-preserving Unicode normaliser for Hindi-English text."""

from __future__ import annotations

import re
import unicodedata

# Preserve all Devanagari letters/matras/marks (\u0900-\u097F), EXCEPT danda/double-danda (\u0964, \u0965)
_KEEP_CHARS_RE = re.compile(r"(?:[^\w\s\u0900-\u097F]|[\u0964\u0965])", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def normalise_unicode(text: str, lowercase_latin: bool = True) -> str:
    """NFC-normalise and strip punctuation while preserving all Devanagari vowel signs."""
    text = unicodedata.normalize("NFC", text)
    if lowercase_latin:
        text = text.lower()
    text = _KEEP_CHARS_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def tokenise_words(text: str, lowercase_latin: bool = True) -> list[str]:
    """Return whitespace-split tokens after vowel-preserving normalisation."""
    norm = normalise_unicode(text, lowercase_latin=lowercase_latin)
    return norm.split() if norm else []


def word_script(word: str) -> str:
    """Classify a token's script: Devanagari, Latin, Mixed, or Other."""
    has_dev = bool(_DEVANAGARI_RE.search(word))
    has_lat = bool(_LATIN_RE.search(word))
    if has_dev and has_lat:
        return "Mixed"
    if has_dev:
        return "Devanagari"
    if has_lat:
        return "Latin"
    return "Other"
