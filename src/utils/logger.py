"""
Centralized logging setup.

Design choice: a single rotating file handler + console handler,
configured once and reused via get_logger(__name__) everywhere else
(the standard Python logging idiom). Rotating (not a single growing
file) matters here because a 24-hour scraping run against a page that
changes its DOM without warning WILL throw repeated exceptions, and an
unbounded log file is its own memory/disk problem.
"""
import logging
import logging.handlers
import os
from pathlib import Path


def get_logger(name: str, log_dir: str = "logs", level: str = "INFO",
                max_bytes: int = 5_242_880, backup_count: int = 5) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers on repeated imports
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    Path(log_dir).mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, "pipeline.log"),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",         # important: tweet content includes Devanagari script etc.
    )
    file_handler.setFormatter(fmt)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger
