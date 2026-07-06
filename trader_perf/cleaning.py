"""Pure cleaning / normalisation transforms.

Everything here is a small pure function over a DataFrame so it can be unit
tested with tiny fixture frames — these are exactly the spots the brief's data
traps hide (``dayfirst`` date parsing, Excel-mangled scientific-notation IDs,
column names with spaces).
"""

from __future__ import annotations

import re

import pandas as pd

# Columns that arrive from Excel as low-precision scientific notation
# (e.g. "8.95E+14"). Read as strings so we neither crash nor pretend the lost
# precision is real; they are NOT used as join keys downstream.
STRING_ID_COLUMNS: tuple[str, ...] = (
    "Account",
    "Coin",
    "Side",
    "Direction",
    "Transaction Hash",
    "Order ID",
    "Trade ID",
    "Timestamp",
    "Crossed",
)

# Explicit format for the human timestamp — DD-MM-YYYY HH:MM. Passing this (or
# dayfirst=True) is mandatory: pandas defaults to MONTH-first and would silently
# turn "02-12-2024" into 12 Feb instead of 2 Dec.
IST_FORMAT = "%d-%m-%Y %H:%M"


def to_snake_case(name: str) -> str:
    """Normalise a raw column label to snake_case.

    >>> to_snake_case("Closed PnL")
    'closed_pnl'
    >>> to_snake_case("Timestamp IST")
    'timestamp_ist'
    >>> to_snake_case("Size USD")
    'size_usd'
    """
    s = name.strip()
    s = re.sub(r"[\s\-/]+", "_", s)  # spaces, hyphens, slashes -> underscore
    s = re.sub(r"[^0-9a-zA-Z_]", "", s)  # drop other punctuation
    s = s.lower()
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with every column relabelled to snake_case."""
    return df.rename(columns={c: to_snake_case(str(c)) for c in df.columns})


def parse_ist(series: pd.Series) -> pd.Series:
    """Parse the ``Timestamp IST`` column to datetime using the explicit
    day-first format. Raises on malformed input rather than guessing."""
    return pd.to_datetime(series, format=IST_FORMAT)


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop fully-duplicated rows. Returns (deduped_df, n_dropped).

    We dedupe on the *whole row* rather than on ``trade_id`` because the raw
    ``trade_id`` is Excel-degraded (scientific notation) and no longer unique.
    """
    n_before = len(df)
    out = df.drop_duplicates().reset_index(drop=True)
    return out, n_before - len(out)


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column null count + percentage, sorted worst-first (for Part A docs)."""
    n = len(df)
    counts = df.isna().sum()
    report = pd.DataFrame(
        {
            "n_missing": counts,
            "pct_missing": (counts / n * 100).round(3) if n else 0.0,
            "dtype": df.dtypes.astype(str),
        }
    )
    return report.sort_values("n_missing", ascending=False)
