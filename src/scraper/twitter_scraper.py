"""
Core scraping logic: given a hashtag, scroll X's search-live timeline and
extract structured Tweet records.

Design notes:

1. Incremental parsing, not "load everything then parse".
   We parse each batch of newly-rendered DOM nodes as we scroll, rather
   than collecting raw HTML for the whole session and parsing at the end.
   This bounds peak memory to "one page of tweets" instead of "24 hours
   of raw HTML", and lets us flush completed batches to disk periodically
   (see storage.py) so a crash at hour 20 doesn't lose everything.

2. Deduplication happens at the point of extraction (a `seen_ids` set
   local to the scrape session) AND again at the storage layer (see
   data/deduplicator.py) -- the first catches "X re-renders the same
   tweet as you scroll past it" (very common), the second catches
   cross-session duplicates when you re-run the scraper.

3. Selectors are centralized in `_SELECTORS` at the top of the class.
   X's DOM structure changes periodically; when it does, this is the
   single place to update, rather than hunting through scroll logic.

4. This module deliberately does NOT implement login/auth automation.
   Scraping public search results while logged out is the only mode
   supported. Attempting to script around X's login flow (especially
   with stored credentials) is both a bigger ToS/legal exposure and out
   of scope for what a "no paid API" constraint is asking for.
"""
import re
import time
from datetime import datetime
from typing import List, Optional, Set

from selenium.webdriver.common.by import By
from selenium.common.exceptions import NoSuchElementException, StaleElementReferenceException

from src.data.models import Tweet
from src.scraper.rate_limiter import TokenBucket, BackoffPolicy, human_pause
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SELECTORS = {
    "tweet_article": "article[data-testid='tweet']",
    "username": "div[data-testid='User-Name'] a",
    "timestamp": "time",
    "content": "div[data-testid='tweetText']",
    "like": "div[data-testid='like'] span",
    "retweet": "div[data-testid='retweet'] span",
    "reply": "div[data-testid='reply'] span",
}

_MENTION_RE = re.compile(r"@(\w+)")
_HASHTAG_RE = re.compile(r"#(\w+)")


def _parse_count(text: str) -> int:
    """X renders counts like '1.2K', '3M', '' (zero). Normalize to int."""
    if not text:
        return 0
    text = text.strip().upper().replace(",", "")
    multiplier = 1
    if text.endswith("K"):
        multiplier, text = 1_000, text[:-1]
    elif text.endswith("M"):
        multiplier, text = 1_000_000, text[:-1]
    try:
        return int(float(text) * multiplier)
    except ValueError:
        return 0


class TwitterScraper:
    def __init__(self, driver, config: dict):
        self.driver = driver
        self.cfg = config["scraping"]
        rl_cfg = config["rate_limit"]
        self.bucket = TokenBucket(rl_cfg["refill_rate"], rl_cfg["bucket_size"])
        self.backoff = BackoffPolicy(
            rl_cfg["backoff_base_seconds"], rl_cfg["backoff_max_seconds"],
            rl_cfg["backoff_multiplier"], rl_cfg["max_consecutive_failures"],
        )
        self.seen_ids: Set[str] = set()

    def scrape_hashtag(self, hashtag: str, target_count: int) -> List[Tweet]:
        query = hashtag.lstrip("#")
        mode = "live" if self.cfg["search_mode"] == "live" else "top"
        url = f"https://x.com/search?q=%23{query}&src=typed_query&f={mode}"
        logger.info("Starting scrape for %s -> %s", hashtag, url)

        collected: List[Tweet] = []
        idle_scrolls = 0
        low, high = self.cfg["scroll_pause_range"]

        try:
            self.driver.get(url)
        except Exception as exc:
            logger.error("Failed to load %s: %s", url, exc)
            return collected

        human_pause(2, 4)  # let initial content render

        for attempt in range(self.cfg["max_scroll_attempts"]):
            if len(collected) >= target_count:
                break
            if self.backoff.circuit_tripped():
                logger.error("Circuit breaker tripped for %s after %d failures",
                              hashtag, self.backoff.consecutive_failures)
                break

            self.bucket.acquire()
            new_this_round = self._extract_visible_tweets(hashtag, collected)

            if new_this_round == 0:
                idle_scrolls += 1
                if idle_scrolls >= self.cfg["idle_scroll_retry_limit"]:
                    logger.info("No new tweets after %d idle scrolls, stopping %s",
                                idle_scrolls, hashtag)
                    break
            else:
                idle_scrolls = 0
                self.backoff.record_success()

            self._scroll()
            human_pause(low, high)

        logger.info("Finished %s: collected %d tweets", hashtag, len(collected))
        return collected

    def _extract_visible_tweets(self, hashtag: str, collected: List[Tweet]) -> int:
        new_count = 0
        try:
            articles = self.driver.find_elements(By.CSS_SELECTOR, _SELECTORS["tweet_article"])
        except Exception as exc:
            logger.warning("Could not query tweet articles: %s", exc)
            self.backoff.record_failure()
            time.sleep(self.backoff.record_failure())
            return 0

        for art in articles:
            try:
                tweet = self._parse_article(art, hashtag)
            except StaleElementReferenceException:
                continue  # element scrolled out / re-rendered mid-parse; skip, will reappear
            except Exception as exc:
                logger.debug("Skipping unparsable article: %s", exc)
                continue

            if tweet is None or tweet.tweet_id in self.seen_ids:
                continue
            self.seen_ids.add(tweet.tweet_id)
            collected.append(tweet)
            new_count += 1
        return new_count

    def _parse_article(self, art, hashtag: str) -> Optional[Tweet]:
        try:
            link_el = art.find_element(By.CSS_SELECTOR, _SELECTORS["timestamp"])
            timestamp_str = link_el.get_attribute("datetime")
            permalink = link_el.find_element(By.XPATH, "..").get_attribute("href")
        except NoSuchElementException:
            return None
        if not permalink:
            return None
        tweet_id = permalink.rstrip("/").split("/")[-1]

        try:
            username_el = art.find_element(By.CSS_SELECTOR, _SELECTORS["username"])
            handle_text = username_el.text  # "Display Name\n@handle"
        except NoSuchElementException:
            handle_text = ""
        lines = handle_text.split("\n")
        display_name = lines[0] if lines else ""
        username = lines[1].lstrip("@") if len(lines) > 1 else ""

        try:
            content = art.find_element(By.CSS_SELECTOR, _SELECTORS["content"]).text
        except NoSuchElementException:
            content = ""

        likes = self._safe_count(art, _SELECTORS["like"])
        retweets = self._safe_count(art, _SELECTORS["retweet"])
        replies = self._safe_count(art, _SELECTORS["reply"])

        timestamp = (
            datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
            if timestamp_str else datetime.utcnow()
        )

        return Tweet(
            tweet_id=tweet_id,
            username=username,
            display_name=display_name,
            content=content,
            timestamp=timestamp,
            hashtag_source=hashtag,
            likes=likes,
            retweets=retweets,
            replies=replies,
            mentions=_MENTION_RE.findall(content),
            hashtags=_HASHTAG_RE.findall(content),
            url=permalink,
        )

    @staticmethod
    def _safe_count(art, selector: str) -> int:
        try:
            return _parse_count(art.find_element(By.CSS_SELECTOR, selector).text)
        except NoSuchElementException:
            return 0

    def _scroll(self):
        self.driver.execute_script("window.scrollBy(0, arguments[0]);",
                                    900 + int(200 * (0.5 - time.time() % 1)))