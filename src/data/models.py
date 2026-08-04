"""
Core data contract for a single tweet record.

Design choice: a slotted dataclass, not a raw dict.
  - __slots__ cuts per-instance memory ~2-4x vs a dict-backed object,
    which matters when you're holding tens of thousands of these in
    memory before a flush to Parquet.
  - A dataclass gives you a schema with type hints (self-documenting +
    catches bugs like "engagement count is a string" at construction time)
    without the ceremony of a full ORM model, which would be overkill here.
  - Alternative considered: pydantic BaseModel. Pydantic gives you runtime
    validation and JSON (de)serialization for free, which is nice, but
    adds a dependency and a real per-object overhead (validation on every
    construction) for a hot path that runs thousands of times per run.
    For a pipeline this size, dataclass + a thin validate() step is the
    better time/space tradeoff. If this pipeline had to accept records
    from many untrusted sources, pydantic would win.
"""
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Optional


@dataclass(slots=True)
class Tweet:
    tweet_id: str                     # unique id parsed from the tweet permalink
    username: str
    display_name: Optional[str]
    content: str                      # raw, uncleaned text (cleaning is a separate stage)
    timestamp: datetime
    hashtag_source: str                # which search query surfaced this tweet
    likes: int = 0
    retweets: int = 0
    replies: int = 0
    quotes: int = 0
    views: Optional[int] = None
    mentions: List[str] = field(default_factory=list)
    hashtags: List[str] = field(default_factory=list)
    is_verified: bool = False
    url: str = ""
    scraped_at: datetime = field(default_factory=datetime.utcnow)

    def engagement_score(self) -> int:
        # Simple weighted engagement -- retweets/quotes signal stronger
        # endorsement than a like, replies signal discussion/controversy.
        return self.likes + 2 * self.retweets + 2 * self.quotes + self.replies

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        d["scraped_at"] = self.scraped_at.isoformat()
        d["mentions"] = list(self.mentions)
        d["hashtags"] = list(self.hashtags)
        return d
