#!/usr/bin/env python3
"""
Entry point for the analysis stage: loads collected tweets, engineers
features, generates a composite signal, and renders plots.

Usage:
    python scripts/run_analysis.py
    python scripts/run_analysis.py --input data/sample --output data/processed
"""
import argparse
import sys
from pathlib import Path

import yaml
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.feature_engineering import engineer_features
from src.analysis.signal_generator import generate_signals
from src.analysis.visualizer import (
    plot_signal_timeseries, plot_engagement_scatter, plot_hashtag_volume,
)
from src.data.storage import ParquetStore
from src.utils.logger import get_logger


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Analyze collected tweets into trading signals.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--input", default=None, help="Override storage.raw_dir")
    parser.add_argument("--output", default=None, help="Override storage.processed_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("run_analysis", **cfg["logging"])

    input_dir = args.input or cfg["storage"]["raw_dir"]
    output_dir = Path(args.output or cfg["storage"]["processed_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    store = ParquetStore(input_dir)
    df = store.load_all()
    if df.empty:
        logger.error("No data found in %s. Run scripts/run_scraper.py first, "
                      "or point --input at data/sample for a demo run.", input_dir)
        return

    logger.info("Loaded %d tweets", len(df))
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    a_cfg = cfg["analysis"]
    tfidf_matrix, extra, vectorizer = engineer_features(
        df, max_features=a_cfg["tfidf_max_features"],
        ngram_range=tuple(a_cfg["tfidf_ngram_range"]),
    )
    logger.info("TF-IDF matrix: %s (sparse, %d non-zero entries)",
                tfidf_matrix.shape, tfidf_matrix.nnz)

    signals = generate_signals(
        df, extra["lexicon_sentiment"], extra["engagement_score"],
        window_minutes=a_cfg["signal_window_minutes"],
        confidence=a_cfg["confidence_level"],
        n_resamples=a_cfg["bootstrap_resamples"],
    )
    signals_path = output_dir / "signals.csv"
    signals.to_csv(signals_path, index=False)
    logger.info("Wrote %d signal windows -> %s", len(signals), signals_path)

    scatter_df = pd.concat([df[["hashtag_source"]].reset_index(drop=True),
                             extra.reset_index(drop=True)], axis=1)

    plot_signal_timeseries(signals, str(output_dir / "signal_timeseries.png"), a_cfg["plot_dpi"])
    plot_engagement_scatter(scatter_df, str(output_dir / "engagement_scatter.png"),
                             a_cfg["plot_sample_size"], a_cfg["plot_dpi"])
    plot_hashtag_volume(df, str(output_dir / "hashtag_volume.png"),
                         a_cfg["signal_window_minutes"], a_cfg["plot_dpi"])

    logger.info("Analysis complete. Outputs in %s", output_dir)
    print(signals.tail(10).to_string(index=False))


if __name__ == "__main__":
    main()
