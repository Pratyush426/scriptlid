"""Unit tests for Phase 2 Unicode normaliser (vowel-sign preservation)."""

from src.align.lexicon import romanise_hinglish
from src.align.normalise import normalise_unicode, tokenise_words, word_script


def test_normalise_preserves_all_devanagari_vowel_signs() -> None:
    # Matras: ा ि ी ु ू ृ े ै ो ौ + nukta ़ + virama ् + anusvara ं + chandrabindu ँ
    samples = [
        "फ़ाइलें",
        "ट्यूटोरियल",
        "कॉन्फ़िगर",
        "संस्थापित",
        "कार्यशालाएँ",
        "किताबें",
        "ज़रूरत",
        "ख़ुद",
    ]
    for s in samples:
        out = normalise_unicode(s)
        assert out == s, f"Expected {s!r} unchanged, got {out!r}"


def test_normalise_strips_punctuation_and_lowercases_latin() -> None:
    out = normalise_unicode("Hello, स्पोकन-ट्यूटोरियल! 123?")
    assert out == "hello स्पोकन ट्यूटोरियल 123"


def test_word_script_classification() -> None:
    assert word_script("स्पोकन") == "Devanagari"
    assert word_script("spoken") == "Latin"
    assert word_script("लेकिनr") == "Mixed"
    assert word_script("123") == "Other"


def test_tokenise_words() -> None:
    assert tokenise_words("अब file खोलें।") == ["अब", "file", "खोलें"]


def test_romanise_hinglish_single_pass() -> None:
    assert romanise_hinglish("कुछ") == "kuchh"
    assert romanise_hinglish("छोटे") == "chhote"
    assert romanise_hinglish("चाय") == "chay"
    assert romanise_hinglish("ज़्यादा") == "zyada"
    assert romanise_hinglish("ज़रूरी") == "zaruri"
    assert romanise_hinglish("ऑप्शन") == "opshan"
    assert romanise_hinglish("ज्ञान") == "gyan"
    assert romanise_hinglish("वैज्ञानिक") == "vaigyanik"
    assert romanise_hinglish("में") == "men"
    assert romanise_hinglish("हम") == "ham"
    assert romanise_hinglish("और") == "aur"
    assert romanise_hinglish("हैं") == "hain"
