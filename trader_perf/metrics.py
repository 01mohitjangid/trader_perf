"""Trade-level enrichment and the daily / per-trader metric tables.

Metric definitions (kept consistent everywhere — this is the contract the tests
pin down):

* **PnL** = ``closed_pnl`` (realized on close; open-side fills carry 0).
* **Realized trade** = a fill with ``closed_pnl != 0``.
* **Win** = ``closed_pnl > 0`` (implies realized). Win-rate = wins / realized.
* **Trade size** = ``size_usd`` (notional). This also stands in as the
  **risk-appetite proxy** — the dataset has no leverage column.
* **Long/short** comes from ``direction`` (Open Long / Open Short), *not*
  ``side`` (which is only order side BUY/SELL). ``long_share`` = opens long /
  (opens long + opens short).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def enrich_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Add the analytic columns every downstream metric relies on.

    Expects a snake_case frame with a datetime ``timestamp_ist`` column.
    Returns a new frame (does not mutate the input).
    """
    out = df.copy()

    if not np.issubdtype(out["timestamp_ist"].dtype, np.datetime64):
        # dayfirst hardens the fallback path: if raw "DD-MM-YYYY" strings ever
        # reach here directly, they must not be parsed month-first.
        out["timestamp_ist"] = pd.to_datetime(out["timestamp_ist"], dayfirst=True)
    # Canonical daily key = the IST calendar date of the fill (documented choice).
    out["date"] = out["timestamp_ist"].dt.normalize()

    direction = out["direction"].astype("string")
    out["is_open_long"] = direction == config.OPEN_LONG
    out["is_open_short"] = direction == config.OPEN_SHORT
    out["is_close_long"] = direction == config.CLOSE_LONG
    out["is_close_short"] = direction == config.CLOSE_SHORT

    out["closed_pnl"] = pd.to_numeric(out["closed_pnl"], errors="coerce")
    out["size_usd"] = pd.to_numeric(out["size_usd"], errors="coerce")
    out["is_realized"] = out["closed_pnl"].ne(0)
    out["win"] = out["closed_pnl"].gt(0)

    # Risk-appetite proxy #2: trade notional relative to the USD value of the
    # position it acted on. NOT true leverage — labelled a proxy everywhere.
    pos_usd = out["start_position"].abs() * out["execution_price"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = out["size_usd"] / pos_usd
    out["size_to_position"] = ratio.replace([np.inf, -np.inf], np.nan)

    return out


def _win_rate(n_win: pd.Series, n_realized: pd.Series) -> pd.Series:
    """wins / realized, NaN where there were no realized trades."""
    return np.where(n_realized > 0, n_win / n_realized.replace(0, np.nan), np.nan)


def trader_day_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (account, date): the core panel for behaviour + performance."""
    g = df.groupby(["account", "date"], observed=True).agg(
        daily_pnl=("closed_pnl", "sum"),
        n_trades=("closed_pnl", "size"),
        volume_usd=("size_usd", "sum"),
        avg_trade_size=("size_usd", "mean"),
        n_realized=("is_realized", "sum"),
        n_win=("win", "sum"),
        n_open_long=("is_open_long", "sum"),
        n_open_short=("is_open_short", "sum"),
    )
    g = g.reset_index()
    g["win_rate"] = _win_rate(g["n_win"], g["n_realized"])
    denom = (g["n_open_long"] + g["n_open_short"]).replace(0, np.nan)
    g["long_share"] = g["n_open_long"] / denom
    return g


def daily_market_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per date, aggregated across all accounts (the market-wide view)."""
    g = df.groupby("date", observed=True).agg(
        total_pnl=("closed_pnl", "sum"),
        n_trades=("closed_pnl", "size"),
        n_accounts=("account", "nunique"),
        volume_usd=("size_usd", "sum"),
        avg_trade_size=("size_usd", "mean"),
        n_realized=("is_realized", "sum"),
        n_win=("win", "sum"),
        n_open_long=("is_open_long", "sum"),
        n_open_short=("is_open_short", "sum"),
    )
    g = g.reset_index()
    g["win_rate"] = _win_rate(g["n_win"], g["n_realized"])
    denom = (g["n_open_long"] + g["n_open_short"]).replace(0, np.nan)
    g["long_share"] = g["n_open_long"] / denom
    g["pnl_per_trade"] = g["total_pnl"] / g["n_trades"]
    return g


def trader_table(df: pd.DataFrame, trader_day: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per account — the basis for trader segmentation (Part B.3)."""
    if trader_day is None:
        trader_day = trader_day_table(df)

    base = df.groupby("account", observed=True).agg(
        total_pnl=("closed_pnl", "sum"),
        n_trades=("closed_pnl", "size"),
        volume_usd=("size_usd", "sum"),
        median_trade_size=("size_usd", "median"),
        avg_trade_size=("size_usd", "mean"),
        n_realized=("is_realized", "sum"),
        n_win=("win", "sum"),
        n_open_long=("is_open_long", "sum"),
        n_open_short=("is_open_short", "sum"),
        first_day=("date", "min"),
        last_day=("date", "max"),
    )
    base = base.reset_index()
    base["win_rate"] = _win_rate(base["n_win"], base["n_realized"])
    denom = (base["n_open_long"] + base["n_open_short"]).replace(0, np.nan)
    base["long_share"] = base["n_open_long"] / denom

    # Activity + consistency come from the per-day panel.
    per_trader = trader_day.groupby("account", observed=True).agg(
        active_days=("date", "nunique"),
        avg_daily_pnl=("daily_pnl", "mean"),
        pct_profitable_days=("daily_pnl", lambda s: float((s > 0).mean())),
    )
    out = base.merge(per_trader.reset_index(), on="account", how="left")
    out["trades_per_active_day"] = out["n_trades"] / out["active_days"]
    return out


def overall_win_rate(df: pd.DataFrame) -> float:
    """Scalar realized win-rate across all fills (for the Part A summary)."""
    realized = int(df["is_realized"].sum())
    return float(df["win"].sum() / realized) if realized else float("nan")
