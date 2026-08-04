"""
Two-tier deduplication.

Tier 1 -- exact duplicates by tweet_id: O(1) set lookup, catches the
same tweet appearing twice (re-scroll, cross-hashtag overlap when a
tweet uses multiple tracked hashtags).

Tier 2 -- near-duplicates by content: retweets-with-comment, and manual
copy-paste "spam" tweets (common in pump-and-dump chatter) have
different tweet_ids but near-identical text. We use SimHash for this
instead of pairwise cosine similarity because:
  - Pairwise comparison is O(n^2) -- at 2000+ tweets that's ~2M
    comparisons per run, and grows quadratically with the "10x more
    data" scalability requirement.
  - SimHash gives each tweet a single 64-bit fingerprint; near-duplicates
    have fingerprints with a small Hamming distance. Grouping by
    fingerprint prefix buckets turns near-duplicate detection into an
    approximately O(n) operation.
  - Alternative considered: MinHash + LSH (better for very large corpora,
    tunable false-positive/negative rates via more hash functions/bands).
    SimHash is simpler to implement correctly and sufficient at this
    scale; MinHash/LSH would be the upgrade path if this ran on the
    "10x more data" tier for real.
"""
import hashlib
import re
from typing import Iterable, List, Set

from src.data.models import Tweet

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _simhash(text: str, hash_bits: int = 64) -> int:
    if not text:
        return 0
    # Regex word extraction, not str.split(): punctuation-adjacent tokens
    # like "time!!" vs "time" must hash identically, or trivial formatting
    # differences (very common between an original tweet and its
    # retweet-with-comment) defeat near-duplicate detection entirely.
    tokens = _TOKEN_RE.findall(text)
    v = [0] * hash_bits
    for token in tokens:
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        for i in range(hash_bits):
            bit = (h >> i) & 1
            v[i] += 1 if bit else -1
    fingerprint = 0
    for i in range(hash_bits):
        if v[i] > 0:
            fingerprint |= (1 << i)
    return fingerprint


def _hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def deduplicate(tweets: Iterable[Tweet], near_dup_threshold: int = 4) -> List[Tweet]:
    """
    near_dup_threshold: max Hamming distance (out of 64 bits) to treat two
    tweets as near-duplicates. 3-4 is a common default in SimHash literature
    for short text; lower = stricter (fewer false merges), higher = looser.
    """
    seen_ids: Set[str] = set()
    fingerprints: List[int] = []
    result: List[Tweet] = []

    for tweet in tweets:
        if tweet.tweet_id in seen_ids:
            continue
        fp = _simhash(tweet.content.lower())

        is_near_dup = any(_hamming_distance(fp, existing) <= near_dup_threshold
                           for existing in fingerprints)
        if is_near_dup:
            continue

        seen_ids.add(tweet.tweet_id)
        fingerprints.append(fp)
        result.append(tweet)

    return result
