"""
Memory-efficient plotting for potentially large tweet volumes.

Two techniques, matching the two explicit asks in the spec
("streaming plots, data sampling techniques"):

1. Pre-aggregation before plotting (the "streaming" idea, applied
   without needing an actual streaming/online library): rather than
   scatter-plotting every individual tweet, we resample/aggregate with
   pandas .resample()/.groupby() into time buckets FIRST, and only ever
   hold the aggregated (small) result in memory for plotting. This means
   the plotting function's memory footprint is a function of the time
   range / bucket size, not the raw row count -- it does not grow as
   the "10x more data" scenario adds more rows within the same time span.

2. Reservoir sampling for any plot that must show individual points
   (e.g. an engagement-vs-sentiment scatter, where aggregation would
   hide the outlier/viral tweets that matter most). Reservoir sampling
   lets us cap memory at a fixed sample size while giving every tweet an
   equal probability of inclusion, in a single pass over the data (no
   need to know or hold the full row count up front, which also plays
   well with a future streaming/incremental data source).

matplotlib with the 'Agg' backend is used throughout (no GUI backend
held in memory, writes straight to PNG) -- appropriate for a batch/
headless pipeline.
"""
import random
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def reservoir_sample(iterable, k: int, seed: int = 42) -> list:
    rng = random.Random(seed)
    sample: List = []
    for i, item in enumerate(iterable):
        if i < k:
            sample.append(item)
        else:
            j = rng.randint(0, i)
            if j < k:
                sample[j] = item
    return sample


def plot_signal_timeseries(signals_df: pd.DataFrame, out_path: str, dpi: int = 110):
    """signals_df is already aggregated (one row per time window) -- this
    never touches raw per-tweet data, so it's cheap regardless of corpus size."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(signals_df["window_start"], signals_df["composite_signal"],
            color="#1f6feb", linewidth=1.6, label="Composite signal")
    ax.fill_between(signals_df["window_start"], signals_df["ci_lower"], signals_df["ci_upper"],
                     color="#1f6feb", alpha=0.15, label="Confidence interval")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title("Composite sentiment signal over time")
    ax.set_xlabel("Time window")
    ax.set_ylabel("Signal (-1 bearish .. +1 bullish)")
    ax.legend(loc="upper right", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_engagement_scatter(df: pd.DataFrame, out_path: str, sample_size: int = 5000, dpi: int = 110):
    """Uses reservoir sampling when the corpus exceeds sample_size, so
    peak memory for this plot is bounded at sample_size points no matter
    how large the input dataframe is."""
    records = df[["engagement_score", "lexicon_sentiment"]].itertuples(index=False, name=None)
    if len(df) > sample_size:
        points = reservoir_sample(records, sample_size)
    else:
        points = list(records)

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(xs, ys, s=8, alpha=0.35, color="#238636")
    ax.set_xscale("symlog")
    ax.set_title(f"Engagement vs. sentiment (n={len(points)} of {len(df)} sampled)")
    ax.set_xlabel("Engagement score (log scale)")
    ax.set_ylabel("Lexicon sentiment")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_hashtag_volume(df: pd.DataFrame, out_path: str, window_minutes: int = 30, dpi: int = 110):
    """Aggregated bar/line chart of tweet volume per hashtag per window --
    again, aggregation happens in pandas before anything reaches matplotlib."""
    work = df.copy()
    work["window"] = work["timestamp"].dt.floor(f"{window_minutes}min")
    pivot = work.groupby(["window", "hashtag_source"]).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    pivot.plot(ax=ax, linewidth=1.4)
    ax.set_title("Tweet volume by hashtag over time")
    ax.set_xlabel("Time window")
    ax.set_ylabel("Tweet count")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
