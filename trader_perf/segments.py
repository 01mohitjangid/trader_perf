"""Trader segmentation (Part B.3).

Three median-split segments over the per-account table. With only ~32 accounts a
median split is more robust than fine terciles and keeps groups interpretable.

* **Risk appetite** (leverage proxy): high vs low by *median trade notional*.
* **Frequency**: frequent vs infrequent by *number of trades*.
* **Consistency**: consistent vs inconsistent by *share of profitable days*.
"""

from __future__ import annotations

import pandas as pd

from . import config

# Behavioural features used to cluster traders into archetypes (bonus).
CLUSTER_FEATURES: list[str] = [
    "trades_per_active_day",
    "median_trade_size",
    "win_rate",
    "pct_profitable_days",
    "long_share",
    "avg_daily_pnl",
]


def _median_split(s: pd.Series, high: str, low: str) -> pd.Series:
    """Label values >= median as *high*, else *low* (NaN stays NaN)."""
    med = s.median()
    return pd.Series(
        [high if pd.notna(v) and v >= med else (low if pd.notna(v) else pd.NA) for v in s],
        index=s.index,
        dtype="string",
    )


def label_segments(trader_tbl: pd.DataFrame) -> pd.DataFrame:
    """Add the three segment label columns to a per-account ``trader_table``."""
    out = trader_tbl.copy()
    out["risk_segment"] = _median_split(out["median_trade_size"], "High notional", "Low notional")
    out["frequency_segment"] = _median_split(out["n_trades"], "Frequent", "Infrequent")
    out["consistency_segment"] = _median_split(
        out["pct_profitable_days"], "Consistent", "Inconsistent"
    )
    return out


def cluster_traders(
    trader_tbl: pd.DataFrame, k: int = 3, feature_cols: list[str] | None = None
) -> pd.DataFrame:
    """Bonus: cluster traders into *k* behavioural archetypes with seeded KMeans.

    Returns a copy of ``trader_tbl`` with an integer ``cluster`` column. The
    features are standardised first so no single large-scale feature dominates.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    cols = feature_cols or CLUSTER_FEATURES
    x = trader_tbl[cols].copy()
    x = x.fillna(x.median(numeric_only=True))
    x_scaled = StandardScaler().fit_transform(x)

    km = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10)
    out = trader_tbl.copy()
    out["cluster"] = km.fit_predict(x_scaled).astype(int)
    return out


def cluster_profile(clustered: pd.DataFrame) -> pd.DataFrame:
    """Mean behaviour per archetype, to name the clusters in the write-up."""
    prof = clustered.groupby("cluster", observed=True).agg(
        n_traders=("account", "nunique"),
        total_pnl=("total_pnl", "sum"),
        avg_win_rate=("win_rate", "mean"),
        avg_pct_profitable_days=("pct_profitable_days", "mean"),
        median_trade_size=("median_trade_size", "median"),
        avg_trades_per_active_day=("trades_per_active_day", "mean"),
        avg_long_share=("long_share", "mean"),
    )
    return prof.reset_index()


def segment_profile(labelled: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """Summarise a segment: size, avg performance, behaviour — for the write-up."""
    prof = labelled.groupby(segment_col, observed=True).agg(
        n_traders=("account", "nunique"),
        total_pnl=("total_pnl", "sum"),
        avg_win_rate=("win_rate", "mean"),
        avg_pct_profitable_days=("pct_profitable_days", "mean"),
        median_trade_size=("median_trade_size", "median"),
        avg_trades_per_active_day=("trades_per_active_day", "mean"),
        avg_long_share=("long_share", "mean"),
    )
    return prof.reset_index()
