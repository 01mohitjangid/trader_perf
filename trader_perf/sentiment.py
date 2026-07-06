"""Fear & Greed sentiment transforms.

The raw index has **five** classes (Extreme Fear … Extreme Greed). The brief
frames the study as "Fear vs Greed", so we collapse the extremes into their
parent bucket and keep **Neutral as its own explicit bucket** — it is reported
alongside, never silently dropped.
"""

from __future__ import annotations

import pandas as pd

from . import cleaning, config


def bucket_series(classification: pd.Series) -> pd.Series:
    """Map the 5-class ``classification`` to the 3-bucket {Fear, Neutral, Greed}.

    Values outside the known set map to NaN (surfaced, not hidden).
    """
    return classification.map(config.SENTIMENT_BUCKET)


def build_daily_sentiment(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise the raw Fear & Greed frame to one tidy row per calendar day.

    Output columns: ``date`` (datetime, midnight), ``fng_value`` (0-100),
    ``classification`` (raw 5-class), ``sentiment`` (3-bucket).
    """
    df = cleaning.normalise_columns(raw)
    df = df.rename(columns={"value": "fng_value"})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["classification"] = df["classification"].astype("string").str.strip()
    df["sentiment"] = bucket_series(df["classification"])

    # One row per date. Duplicates would silently inflate the trade side of the
    # merge, so collapse defensively (keep the last reading for a given day).
    df = (
        df.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .loc[:, ["date", "fng_value", "classification", "sentiment"]]
        .reset_index(drop=True)
    )

    df["classification"] = pd.Categorical(
        df["classification"], categories=config.SENTIMENT_ORDER_5, ordered=True
    )
    df["sentiment"] = pd.Categorical(
        df["sentiment"], categories=config.SENTIMENT_ORDER, ordered=True
    )
    return df
