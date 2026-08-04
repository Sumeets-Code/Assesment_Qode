import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.cleaner import clean_text, normalize_for_features


def test_strips_urls():
    assert "http" not in clean_text("Nifty breaking out https://t.co/abc123")


def test_normalizes_unicode_and_preserves_devanagari():
    raw = "निफ्टी आज तेजी में #nifty50 @trader_ram"
    out = clean_text(raw)
    assert "निफ्टी" in out


def test_feature_normalization_strips_mentions_and_hash():
    cleaned = clean_text("Bullish on #banknifty @someone check this out")
    features = normalize_for_features(cleaned)
    assert "@" not in features
    assert "#" not in features
    assert "banknifty" in features


def test_empty_input():
    assert clean_text("") == ""
    assert normalize_for_features("") == ""
