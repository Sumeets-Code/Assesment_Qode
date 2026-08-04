# Technical Approach: Design Decisions & Alternatives

This document goes deeper than the module docstrings on the *why*, and is
honest about where a real production system would diverge from this
24-hour-scoped build.

## 1. Scraping strategy

**Chosen: Selenium, one browser instance per hashtag, logged-out public search.**

Alternatives considered:

| Approach | Pros | Cons | Why not chosen |
|---|---|---|---|
| **Twitter/X official API** | Reliable, structured, ToS-compliant | Paid tier required for meaningful search volume | Explicitly disallowed by the assignment |
| **Playwright** instead of Selenium | True async API, generally faster, better modern browser automation ergonomics, built-in auto-waiting | Slightly less ubiquitous in existing tooling/tutorials; assignment explicitly suggested Selenium | Selenium chosen to match the assignment's suggestion; the scraper's interface (`TwitterScraper`) is written so the Selenium-specific calls are isolated in `_parse_article`/`_scroll` — swapping to Playwright would mean rewriting those two methods, not the whole architecture |
| **Direct HTTP + `requests`/`httpx`** against X's internal GraphQL endpoints (reverse-engineered) | Much faster, no browser overhead | X's internal APIs require auth tokens extracted from a real session, change frequently, and reverse-engineering them sits closer to "circumventing access controls" than "reading a public page" | Higher legal/ToS risk for marginal speed gain; not worth it for this exercise |
| **Third-party scraping libraries** (snscrape, twscrape, etc.) | Handles a lot of the DOM/API fragility for you | Most either depend on the old API (now paid/broken) or on the same internal-GraphQL approach above, and are frequently broken by X changes with no SLA | Same risk profile as direct HTTP, plus an external dependency I can't audit line-by-line in this timeframe |

**Login vs. logged-out search:** the scraper only hits the public,
logged-out search page. Automating a real login (storing/replaying
credentials via Selenium) is both a bigger ToS exposure and unnecessary —
public hashtag search is sufficient for the assignment's scope. It also
means the code never needs to handle 2FA, account suspension risk, or
credential storage/security, which would otherwise be a real concern for
a "production-ready" scraper.

**Handling anti-bot measures "creatively":** the approach taken is
*camouflage, not evasion* — realistic user agents, disabling the
`navigator.webdriver` flag, human-like scroll timing via a token-bucket
rate limiter (`src/scraper/rate_limiter.py`), and randomized viewport
sizes. Deliberately **not** attempted: CAPTCHA solving, IP rotation via
proxies to dodge bans, or session/cookie forgery. If the page challenges
the scraper with a CAPTCHA, the correct behavior is to back off (the
circuit-breaker in `BackoffPolicy`), not escalate — a scraper that fights
harder against explicit anti-automation defenses is a scraper actively
working around access controls, which is a different (and worse) risk
category than "polite scraping of public pages."

## 2. Data structures & storage

**Tweet record: a `@dataclass(slots=True)`, not a dict or a Pydantic model.**
See `src/data/models.py` docstring for the full reasoning. Short version:
`__slots__` gives meaningful memory savings at the volumes this pipeline
handles (tens of thousands of in-memory objects between scrape and flush),
without Pydantic's per-construction validation overhead, which isn't
needed here because the scraper itself is the only producer of `Tweet`
objects (there's no untrusted external input to validate against).

**Storage: partitioned Parquet over CSV, JSON, or SQLite.**
Full reasoning in `src/data/storage.py`. The short version: the dominant
downstream access pattern is "read a few columns, filter by date/hashtag,
vectorize with pandas/sklearn" — exactly what columnar + partitioned
storage is built for. SQLite would be the better choice if a non-Python
consumer needed ad-hoc SQL access; that's not this pipeline's requirement.

**Deduplication: two-tier, not a single pass.**
Exact-match on `tweet_id` is trivial (a set). Near-duplicate detection
uses SimHash (`src/data/deduplicator.py`) instead of pairwise cosine
similarity specifically because pairwise comparison is O(n²) and this
pipeline is explicitly asked to consider "10x more data" — an O(n²)
step would dominate runtime at that scale. SimHash fingerprinting is
closer to O(n·k) where k is the (small, capped) number of existing
fingerprints checked against; the honest caveat is that as currently
implemented, `deduplicate()` still checks each new fingerprint against
*all* prior fingerprints in the batch — a genuine 10x-scale version
would add fingerprint-prefix bucketing (only compare within buckets that
share the top N bits) to get closer to true O(n). That's flagged as a
known scaling limitation, not hidden.

## 3. Text-to-signal conversion

**TF-IDF + a small hand-built lexicon, not word/sentence embeddings.**
Full reasoning in `src/analysis/feature_engineering.py`. The core tradeoff:
TF-IDF is lightweight, fast to fit, interpretable, and requires no model
download — all of which matter for "memory-efficient" and "no paid APIs."
Its weakness is that it has no real semantic understanding: it can't tell
that "moon" and "rocket emoji" mean the same bullish thing it's never seen
associated as tokens before. A fine-tuned domain sentiment model (e.g. a
FinBERT variant trained on Indian market chatter) would likely produce a
better signal in production, at the cost of a much heavier compute/memory
footprint and a training data problem (labeled Indian-market tweet
sentiment data isn't something that exists off-the-shelf).

**Sparse matrices held sparse end-to-end.** The TF-IDF matrix is never
densified for the full corpus — this is the actual mechanism behind
"memory-efficient," not just a description of intent. See the module
docstring for the concrete memory-size comparison.

**Confidence intervals via bootstrap, not a normal approximation.**
Tweet engagement is heavy-tailed (a few viral tweets dominate), which
breaks the CLT-based assumption behind `mean ± 1.96·SE`. Bootstrap
resampling makes no distributional assumption, at the cost of more
compute — acceptable at this data volume, and the resample count
(`bootstrap_resamples` in config) is the explicit knob to trade
accuracy for speed at larger scale.

## 4. Visualization at scale

Two explicit techniques per the assignment ("streaming plots, data
sampling techniques") are implemented literally, not just referenced:

1. **Pre-aggregation before plotting** — `plot_signal_timeseries` and
   `plot_hashtag_volume` only ever receive already-windowed/aggregated
   data. Memory scales with the number of time windows, not raw tweet
   count.
2. **Reservoir sampling** — `plot_engagement_scatter` uses a classic
   single-pass reservoir sample (`src/analysis/visualizer.py`) to cap
   memory at a fixed sample size for any plot that needs individual
   (non-aggregated) points, giving every row equal inclusion probability
   without needing to know the total row count upfront.

## 5. Concurrency & scalability to "10x more data"

Threads (`ThreadPoolExecutor`), not multiprocessing or asyncio, for the
scraping stage — reasoning in `src/utils/concurrency.py`. The scrape
workload is I/O-bound (waiting on page loads/rendering), and each worker
already spawns a full Chrome process, so threads avoid the extra overhead
of N separate Python interpreters that multiprocessing would add.

What would actually change at 10x data volume:
- **Storage**: partition compaction (`compact_partitions`) becomes more
  important to run regularly rather than once at the end, to keep
  per-partition file counts (and therefore read-time file-open overhead)
  bounded.
- **Deduplication**: SimHash fingerprint bucketing (noted above) becomes
  necessary rather than optional.
- **Feature engineering**: `TfidfVectorizer.fit_transform` on the full
  corpus still fits comfortably in memory at 10x (sparse matrices scale
  with vocabulary size, which is capped by `max_features`, not raw row
  count) — this is the one place the current design already scales
  cleanly without modification.
- **Signal generation**: bootstrap resample count would need to be
  reduced, or resampling swapped for a faster approximate CI method
  (e.g. a normal approximation with a heavy-tail correction), since
  bootstrap cost scales with both window count and resamples-per-window.

## 6. What's deliberately out of scope

- Actual trade execution or backtesting against the generated signal —
  the assignment asks for signal generation, not a full trading system.
- A production task scheduler (cron/Airflow) to run the scraper every
  24h — `scripts/run_scraper.py` is designed to be triggered by one,
  but adding the orchestration layer itself felt out of scope for a
  focused submission.
- Multi-language sentiment beyond the lexicon's Hindi/Hinglish terms —
  genuinely robust code-mixed Indian-language sentiment is a research
  problem in its own right, not something to bolt on convincingly in
  this timeframe.
