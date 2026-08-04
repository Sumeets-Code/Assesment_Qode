#!/usr/bin/env python3
"""
Entry point for the scraping stage.

Usage:
    python scripts/run_scraper.py
    python scripts/run_scraper.py --hashtags nifty50 sensex --headless

Concurrency model: one Chrome/Selenium instance PER hashtag, run via
ThreadPoolExecutor (see src/utils/concurrency.py for why threads).
max_workers is deliberately small (default 2) -- each Chrome instance
is itself heavy (100-300MB RSS), so "concurrent" here trades some wall
-clock time for a hard cap on memory/CPU, which matters if this runs on
a modest CI runner or laptop rather than a beefy server.
"""
import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.deduplicator import deduplicate
from src.data.storage import ParquetStore
from src.scraper.selenium_driver import build_driver
from src.scraper.twitter_scraper import TwitterScraper
from src.utils.concurrency import run_concurrent
from src.utils.logger import get_logger


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def scrape_one_hashtag(args) -> list:
    hashtag, cfg, target = args
    driver = build_driver(headless=cfg["scraping"]["headless"])
    try:
        scraper = TwitterScraper(driver, cfg)
        tweets = scraper.scrape_hashtag(hashtag, target)
    finally:
        driver.quit()
    return tweets


def main():
    parser = argparse.ArgumentParser(description="Scrape Indian stock market tweets.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--hashtags", nargs="*", default=None,
                         help="Override hashtags from config, e.g. nifty50 sensex")
    parser.add_argument("--headless", action="store_true", default=None)
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("run_scraper", **cfg["logging"])

    if args.hashtags:
        cfg["scraping"]["hashtags"] = [f"#{h.lstrip('#')}" for h in args.hashtags]
    if args.headless is not None:
        cfg["scraping"]["headless"] = args.headless

    hashtags = cfg["scraping"]["hashtags"]
    per_tag_target = cfg["scraping"]["per_tag_minimum"]

    logger.info("Launching scrape for %d hashtags, target %d tweets/tag",
                len(hashtags), per_tag_target)

    tasks = [(h, cfg, per_tag_target) for h in hashtags]
    results = run_concurrent(tasks, scrape_one_hashtag, max_workers=args.max_workers)

    store = ParquetStore(cfg["storage"]["raw_dir"], cfg["storage"]["parquet_compression"])
    scrape_date = date.today().isoformat()
    total_written = 0

    for (hashtag, _cfg, _target), tweets, exc in results:
        if exc is not None:
            logger.error("Hashtag %s failed: %s", hashtag, exc)
            continue
        deduped = deduplicate(tweets)
        logger.info("%s: %d raw -> %d after dedup", hashtag, len(tweets), len(deduped))
        store.append_batch(deduped, scrape_date, hashtag)
        total_written += len(deduped)

    store.compact_partitions()
    logger.info("Scrape complete. Total unique tweets written: %d", total_written)

    if total_written < cfg["scraping"]["target_tweet_count"]:
        logger.warning(
            "Collected %d tweets, below the %d target. This is expected if X's search "
            "throttled us or the hashtags were quiet -- re-run to top up, or widen "
            "lookback_hours in config.",
            total_written, cfg["scraping"]["target_tweet_count"],
        )


if __name__ == "__main__":
    main()
