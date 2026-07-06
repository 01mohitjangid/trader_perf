"""Loading + caching of the two raw datasets.

The 47 MB / 211k-row trades CSV is parsed **once** (with the trap-safe dtypes and
day-first date parsing) and cached to Parquet; later runs load the Parquet, which
is far faster. This keeps the notebook's restart-&-run-all cheap.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import cleaning, config, metrics, sentiment


def load_trades(
    path: Path | None = None,
    use_cache: bool = True,
    write_cache: bool = True,
) -> pd.DataFrame:
    """Load + clean the trades: trap-safe dtypes, day-first dates, snake_case.

    Returns the cleaned (not yet enriched) frame. Cached to
    ``data/processed/trades_clean.parquet``.
    """
    path = path or config.RAW_TRADES_CSV
    cache = config.PROCESSED_DIR / "trades_clean.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    dtype = dict.fromkeys(cleaning.STRING_ID_COLUMNS, "string")
    raw = pd.read_csv(path, dtype=dtype)
    df = cleaning.normalise_columns(raw)
    # Authoritative time = human IST column, parsed day-first.
    df["timestamp_ist"] = cleaning.parse_ist(df["timestamp_ist"])
    df, _ = cleaning.drop_exact_duplicates(df)

    if write_cache:
        config.ensure_output_dirs()
        df.to_parquet(cache, index=False)
    return df


def load_prepared_trades(use_cache: bool = True) -> pd.DataFrame:
    """Load + clean + enrich the trades (adds the analytic columns)."""
    return metrics.enrich_trades(load_trades(use_cache=use_cache))


def load_sentiment(path: Path | None = None) -> pd.DataFrame:
    """Load the Fear & Greed index as a tidy one-row-per-day frame."""
    path = path or config.RAW_SENTIMENT_CSV
    raw = pd.read_csv(path)
    return sentiment.build_daily_sentiment(raw)
