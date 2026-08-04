"""
Token-bucket rate limiter + exponential backoff, used to throttle our own
scroll/request cadence and to back off when X starts serving us degraded
pages (login walls, "rate limit exceeded" banners, empty responses).

Why token bucket over a fixed sleep(N)?
  A fixed delay is either too slow (wastes the 24h budget) or too fast
  (looks robotic and trips anti-bot heuristics faster). A token bucket
  lets us burst a little (mimicking a human who scrolls fast then pauses
  to read) while enforcing a hard average rate over time.

Why exponential backoff with jitter on failure?
  Standard practice for any scraping/API client: back off aggressively on
  repeated failures so we don't hammer a page that's actively rate-limiting
  us (which usually makes things worse and can trigger IP-level blocks).
  The "randomized" pause range for scrolling already does the jitter work.
"""
import random
import time
from dataclasses import dataclass


@dataclass
class TokenBucket:
    refill_rate: float      # tokens added per second
    bucket_size: float      # max tokens (burst capacity)
    _tokens: float = None
    _last_refill: float = None

    def __post_init__(self):
        self._tokens = self.bucket_size
        self._last_refill = time.monotonic()

    def _refill(self):
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.bucket_size, self._tokens + elapsed * self.refill_rate)
        self._last_refill = now

    def acquire(self, tokens: float = 1.0) -> float:
        """Blocks until `tokens` are available. Returns seconds waited."""
        waited = 0.0
        while True:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return waited
            deficit = tokens - self._tokens
            sleep_for = deficit / self.refill_rate
            time.sleep(sleep_for)
            waited += sleep_for


class BackoffPolicy:
    def __init__(self, base_seconds: float = 30, max_seconds: float = 900,
                 multiplier: float = 2.0, max_failures: int = 5):
        self.base = base_seconds
        self.max = max_seconds
        self.multiplier = multiplier
        self.max_failures = max_failures
        self.consecutive_failures = 0

    def record_failure(self) -> float:
        """Returns how long to sleep before the next attempt."""
        self.consecutive_failures += 1
        delay = min(self.max, self.base * (self.multiplier ** (self.consecutive_failures - 1)))
        delay += random.uniform(0, delay * 0.25)   # jitter, avoids thundering-herd-with-self
        return delay

    def record_success(self):
        self.consecutive_failures = 0

    def circuit_tripped(self) -> bool:
        return self.consecutive_failures >= self.max_failures


def human_pause(low: float, high: float):
    time.sleep(random.uniform(low, high))
