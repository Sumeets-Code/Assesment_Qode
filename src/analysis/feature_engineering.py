"""
Text -> numerical signal conversion.

Approach: TF-IDF + a small set of hand-engineered domain features, not a
full embedding model (e.g. sentence-transformers).

Why TF-IDF over word embeddings here:
  - No paid APIs, and downloading a multi-hundred-MB embedding model
    isn't "lightweight" for what's meant to be a reproducible take-home
    -- TF-IDF via scikit-learn is a few KB of vocabulary, fits the
    "memory-efficient" requirement directly, and is fast to fit on
    ~2000-20000 documents.
  - Indian market Twitter is domain-specific slang-heavy ("bullish",
    "breakout", stock tickers, Hinglish). A generic pretrained embedding
    (trained mostly on general web text) doesn't necessarily represent
    this vocabulary well without fine-tuning, which is out of scope here.
  - TF-IDF vectors are directly interpretable (which n-grams drove a
    signal), which matters for a trading signal you eventually have to
    trust/debug -- embeddings are a black box by comparison.
  Tradeoff acknowledged: TF-IDF ignores word order/semantics beyond
  n-grams, and can't generalize to a new slang term it never saw in
  training. If this were a production system rather than an assignment,
  a fine-tuned FinBERT-style model (there are open, non-paid ones) would
  likely outperform TF-IDF on sentiment specifically -- see
  docs/TECHNICAL_APPROACH.md for that discussion.

We combine TF-IDF with a small hand-built bullish/bearish lexicon and
engagement-based features, because raw TF-IDF alone has no notion of
sentiment direction -- it just says "this document uses these words".
"""
import re
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.cleaner import normalize_for_features

# A small, transparent domain lexicon. In production this would be learned/
# expanded from labeled data; here it's intentionally simple and auditable.
_BULLISH_TERMS = {
    "buy", "bullish", "breakout", "rally", "surge", "upside", "long",
    "target", "support", "accumulate", "uptrend", "gain", "profit",
    "tejji", "badhega",
}
_BEARISH_TERMS = {
    "sell", "bearish", "breakdown", "crash", "correction", "downside",
    "short", "resistance", "dump", "downtrend", "loss", "mandi", "girega",
}


def _lexicon_score(tokens: list) -> float:
    if not tokens:
        return 0.0
    bull = sum(1 for t in tokens if t in _BULLISH_TERMS)
    bear = sum(1 for t in tokens if t in _BEARISH_TERMS)
    total = bull + bear
    if total == 0:
        return 0.0
    return (bull - bear) / total   # in [-1, 1]


def engineer_features(df: pd.DataFrame, max_features: int = 3000,
                       ngram_range: Tuple[int, int] = (1, 2)):
    """
    Returns (tfidf_matrix, extra_features_df, vectorizer).
    tfidf_matrix stays sparse throughout -- never densified for the full
    corpus, which is what actually makes this "memory efficient": a dense
    2000 x 3000 float64 matrix is ~48MB, trivial here, but a dense
    20000 x 3000 matrix (the "10x more data" case) is ~480MB just for
    one intermediate array. Keeping scipy.sparse.csr_matrix end-to-end
    means memory scales with actual non-zero entries, not the full grid.
    """
    normalized = df["content"].fillna("").map(normalize_for_features)
    tokens_series = normalized.map(str.split)

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,           # drop hapax legomena -- mostly noise/typos at this corpus size
        sublinear_tf=True,  # log-scale term frequency, standard for social-media-length text
    )
    tfidf_matrix = vectorizer.fit_transform(normalized)

    extra = pd.DataFrame({
        "lexicon_sentiment": tokens_series.map(_lexicon_score),
        "engagement_score": (
            df["likes"].fillna(0) + 2 * df["retweets"].fillna(0) + df["replies"].fillna(0)
        ),
        "content_length": normalized.map(len),
        "hashtag_count": df["hashtags"].map(lambda h: len(h) if isinstance(h, list) else 0),
    })

    return tfidf_matrix, extra, vectorizer
