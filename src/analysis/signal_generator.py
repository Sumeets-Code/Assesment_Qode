"""
Aggregates per-tweet features into a composite, time-windowed trading
signal with a confidence interval.

Design:
1. Bucket tweets into fixed time windows (default 30 min -- roughly
   matching how fast Indian intraday sentiment narratives can shift
   around market open/close and news events).
2. Within each window, compute an engagement-weighted average of the
   lexicon sentiment score (a tweet with 500 likes should move the
   signal more than one with 0).
3. Confidence interval via bootstrap resampling of tweets within the
   window, not a closed-form normal-approximation CI.
   Why bootstrap: tweet engagement is extremely heavy-tailed (a handful
   of viral tweets dominate the mean), which violates the normality
   assumption a simple mean +/- 1.96*SE relies on. Bootstrap resampling
   makes no distributional assumption and is cheap at this scale
   (500 resamples x a few hundred tweets/window is trivial compute).
   The tradeoff is compute cost that scales with resamples x window
   count x window size -- fine here, would need down-sampling per
   window at the "10x data" tier (see visualizer.py's sampling approach
   for the same idea applied to plotting).
"""
from typing import Tuple

import numpy as np
import pandas as pd


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total_w = weights.sum()
    if total_w == 0:
        return float(np.mean(values)) if len(values) else 0.0
    return float(np.average(values, weights=weights))


def _bootstrap_ci(values: np.ndarray, weights: np.ndarray, n_resamples: int,
                   confidence: float) -> Tuple[float, float]:
    if len(values) == 0:
        return (0.0, 0.0)
    n = len(values)
    rng = np.random.default_rng(seed=42)   # deterministic for reproducible reports
    idx = rng.integers(0, n, size=(n_resamples, n))
    resample_means = np.array([_weighted_mean(values[i], weights[i]) for i in idx])
    alpha = (1 - confidence) / 2
    lower = float(np.quantile(resample_means, alpha))
    upper = float(np.quantile(resample_means, 1 - alpha))
    return lower, upper


def generate_signals(df: pd.DataFrame, lexicon_sentiment: pd.Series,
                      engagement_score: pd.Series, window_minutes: int = 30,
                      confidence: float = 0.90, n_resamples: int = 500) -> pd.DataFrame:
    work = df[["timestamp"]].copy()
    work["sentiment"] = lexicon_sentiment.values
    work["weight"] = 1.0 + engagement_score.values   # +1 so zero-engagement tweets still count
    work["window"] = work["timestamp"].dt.floor(f"{window_minutes}min")

    rows = []
    for window, group in work.groupby("window"):
        values = group["sentiment"].to_numpy()
        weights = group["weight"].to_numpy()
        signal = _weighted_mean(values, weights)
        lo, hi = _bootstrap_ci(values, weights, n_resamples, confidence)
        rows.append({
            "window_start": window,
            "tweet_count": len(group),
            "composite_signal": signal,
            "ci_lower": lo,
            "ci_upper": hi,
            "signal_direction": "bullish" if signal > 0.05 else
                                 "bearish" if signal < -0.05 else "neutral",
        })

    return pd.DataFrame(rows).sort_values("window_start").reset_index(drop=True)
