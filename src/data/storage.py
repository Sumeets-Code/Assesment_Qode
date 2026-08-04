"""
Parquet-backed storage layer.

Why Parquet over CSV/JSON/SQLite (as the spec suggests, "Parquet preferred"):
  - Columnar storage: analysis code (feature_engineering.py) typically
    reads a handful of columns (content, timestamp, engagement) out of
    ~14 total -- Parquet lets pyarrow skip the rest at the I/O level,
    unlike CSV/JSON which must parse every field of every row.
  - Built-in compression (snappy) + typed schema: smaller on disk than
    CSV, and no "was that column really an int or did pandas infer str
    because of one bad row" surprises.
  - Native support for partitioning (by date/hashtag here), so a 24-hour
    run doesn't require rewriting one giant file -- new partitions are
    just new files, which is also what makes incremental/streaming
    writes safe (see append_batch below).

Why not SQLite: SQLite is a fine alternative for this exact use case
(also single-file, no server) and if the deliverable needed ad-hoc SQL
querying by a non-Python consumer, it'd be a reasonable pick. Parquet
wins here because the immediate downstream consumer is pandas/pyarrow
for vectorized analysis, and columnar layout directly speeds that up.

Partitioning scheme: scrape_date=YYYY-MM-DD/hashtag=<tag>/part.parquet
This means re-running the scraper for "today" only ever touches today's
partition files, and analysis code can prune partitions it doesn't need
(e.g. "only look at #banknifty") without reading the whole dataset.
"""
import os
from pathlib import Path
from typing import List

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.models import Tweet
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SCHEMA = pa.schema([
    ("tweet_id", pa.string()),
    ("username", pa.string()),
    ("display_name", pa.string()),
    ("content", pa.string()),
    ("timestamp", pa.timestamp("us")),
    ("hashtag_source", pa.string()),
    ("likes", pa.int64()),
    ("retweets", pa.int64()),
    ("replies", pa.int64()),
    ("quotes", pa.int64()),
    ("views", pa.float64()),
    ("mentions", pa.list_(pa.string())),
    ("hashtags", pa.list_(pa.string())),
    ("is_verified", pa.bool_()),
    ("url", pa.string()),
    ("scraped_at", pa.timestamp("us")),
])


class ParquetStore:
    def __init__(self, base_dir: str, compression: str = "snappy"):
        self.base_dir = Path(base_dir)
        self.compression = compression
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def append_batch(self, tweets: List[Tweet], scrape_date: str, hashtag: str) -> str:
        """
        Writes one batch as its own file inside the partition directory
        rather than reading-modifying-writing an existing file. Parquet
        files aren't designed for row-level append, so "many small files
        per partition, compacted later" is the standard pattern (same
        approach used by Spark/Hive-style partitioned datasets).
        """
        if not tweets:
            return ""

        df = pd.DataFrame([t.to_dict() for t in tweets])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["scraped_at"] = pd.to_datetime(df["scraped_at"])
        for col in ("quotes", "views"):
            if col not in df.columns:
                df[col] = None

        table = pa.Table.from_pandas(df, schema=_SCHEMA, preserve_index=False)

        part_dir = self.base_dir / f"scrape_date={scrape_date}" / f"hashtag={hashtag.lstrip('#')}"
        part_dir.mkdir(parents=True, exist_ok=True)
        # Filename includes a counter so concurrent hashtag workers never collide.
        existing = list(part_dir.glob("part-*.parquet"))
        out_path = part_dir / f"part-{len(existing):04d}.parquet"

        pq.write_table(table, out_path, compression=self.compression)
        logger.info("Wrote %d rows -> %s", len(df), out_path)
        return str(out_path)

    def load_all(self) -> pd.DataFrame:
        """
        Reads only files matching part-*.parquet under base_dir, rather
        than handing pyarrow the whole directory tree. ParquetDataset(dir)
        tries to open every file it finds as Parquet -- if anything else
        lives under base_dir (e.g. a sibling analysis_output/ folder with
        PNGs/CSVs, or a stray .DS_Store), it throws "magic bytes not
        found" instead of just skipping non-Parquet files. Explicitly
        globbing for our own naming convention sidesteps that entirely.
        """
        files = sorted(self.base_dir.rglob("part-*.parquet"))
        if not files:
            return pd.DataFrame()
        tables = [pq.read_table(f) for f in files]
        return pa.concat_tables(tables).to_pandas()

    def compact_partitions(self):
        """
        Merges the many small part-*.parquet files per partition into one.
        Run this at the end of a scraping session (not during) -- it
        trades a bit of end-of-run I/O for much faster reads afterward
        (fewer file-open overheads, better row-group sizes for pyarrow's
        predicate pushdown).
        """
        for part_dir in self.base_dir.glob("scrape_date=*/hashtag=*"):
            files = sorted(part_dir.glob("part-*.parquet"))
            if len(files) <= 1:
                continue
            table = pa.concat_tables([pq.read_table(f) for f in files])
            merged_path = part_dir / "part-0000.parquet"
            pq.write_table(table, merged_path, compression=self.compression)
            for f in files:
                if f != merged_path:
                    os.remove(f)
            logger.info("Compacted %d files -> %s (%d rows)", len(files), merged_path, table.num_rows)