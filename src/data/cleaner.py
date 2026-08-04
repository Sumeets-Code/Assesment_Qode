"""
Text cleaning + normalization.

Key requirement from the spec: "Handle Unicode and special characters in
Indian language content" -- Indian market Twitter is heavily code-mixed
(Hindi/Marathi/Gujarati written in Devanagari AND in Romanized "Hinglish",
often in the same tweet as English). Two things matter here:

1. Unicode normalization form. We use NFC (Normalization Form Composed).
   Devanagari text scraped from a webpage can arrive with combining
   marks either pre-composed or decomposed depending on how the source
   encoded it; without normalizing to a single canonical form, the same
   visual word can hash/compare as two different strings, silently
   breaking both deduplication and TF-IDF (two "identical" tokens end up
   in different vocabulary slots).

2. We do NOT transliterate or translate. Converting Devanagari to Latin
   script (or English) would lose information relevant to sentiment/
   signal generation, and back-transliteration is lossy and error-prone.
   We keep original-script text as the source of truth and let downstream
   feature engineering opt into script-aware handling if needed.

We also keep two copies of content: `content` (cleaned, still human
readable, used for display/QA) and a further `content_normalized` field
computed downstream for feature engineering (lowercased, URLs/mentions
stripped) -- see feature_engineering.py.
"""
import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")  # zero-width chars X sometimes injects


def clean_text(raw: str) -> str:
    if not raw:
        return ""
    text = unicodedata.normalize("NFC", raw)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _URL_RE.sub("", text)              # strip t.co links; not signal-bearing as text
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def normalize_for_features(cleaned: str) -> str:
    """Aggressive normalization ONLY for the TF-IDF/vectorization path --
    never used for display, since it destroys casing/punctuation info."""
    text = cleaned.lower()
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)      # keep the hashtag word, drop the '#'
    text = re.sub(r"[^\w\s\u0900-\u097F]", " ", text)  # keep word chars + Devanagari block
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text
