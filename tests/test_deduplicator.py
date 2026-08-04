import sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.deduplicator import deduplicate
from src.data.models import Tweet


def _make(tid, content):
    return Tweet(tweet_id=tid, username="u", display_name="U", content=content,
                 timestamp=datetime.utcnow(), hashtag_source="#nifty50")


def test_exact_duplicate_removed():
    tweets = [_make("1", "Nifty breaking resistance"), _make("1", "Nifty breaking resistance")]
    assert len(deduplicate(tweets)) == 1


def test_near_duplicate_removed():
    tweets = [
        _make("1", "nifty is breaking out today big time"),
        _make("2", "nifty is breaking out today big time!!"),
    ]
    assert len(deduplicate(tweets)) == 1


def test_distinct_content_kept():
    tweets = [
        _make("1", "nifty breaking out bullish"),
        _make("2", "sensex crashing badly bearish selloff"),
    ]
    assert len(deduplicate(tweets)) == 2
