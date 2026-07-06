"""Unit tests for the pure transforms — one test per data trap in the brief.

These are the spots a silent bug hides, so they are pinned with tiny fixtures.
Run: ``python -m pytest -q`` from the repo root.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trader_perf import align, cleaning, features, metrics, segments, sentiment


# --------------------------------------------------------------------------- #
# Column normalisation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Closed PnL", "closed_pnl"),
        ("Timestamp IST", "timestamp_ist"),
        ("Size USD", "size_usd"),
        ("Execution Price", "execution_price"),
        ("Trade ID", "trade_id"),
    ],
)
def test_to_snake_case(raw, expected):
    assert cleaning.to_snake_case(raw) == expected


def test_normalise_columns_preserves_values():
    df = pd.DataFrame({"Closed PnL": [1.0], "Size USD": [2.0]})
    out = cleaning.normalise_columns(df)
    assert list(out.columns) == ["closed_pnl", "size_usd"]
    assert out["closed_pnl"].iloc[0] == 1.0


# --------------------------------------------------------------------------- #
# TRAP: day-first date parsing (DD-MM-YYYY, not month-first)
# --------------------------------------------------------------------------- #
def test_parse_ist_is_day_first():
    ts = cleaning.parse_ist(pd.Series(["02-12-2024 22:50"])).iloc[0]
    assert (ts.year, ts.month, ts.day) == (2024, 12, 2)  # 2 Dec, NOT 12 Feb
    assert (ts.hour, ts.minute) == (22, 50)


def test_parse_ist_unambiguous_day_over_12():
    ts = cleaning.parse_ist(pd.Series(["25-01-2025 00:00"])).iloc[0]
    assert (ts.year, ts.month, ts.day) == (2025, 1, 25)


# --------------------------------------------------------------------------- #
# TRAP: Excel scientific-notation IDs must be kept as strings, not floats
# --------------------------------------------------------------------------- #
def test_id_columns_configured_as_strings():
    for col in ("Trade ID", "Timestamp", "Order ID", "Account"):
        assert col in cleaning.STRING_ID_COLUMNS


def test_drop_exact_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    out, dropped = cleaning.drop_exact_duplicates(df)
    assert dropped == 1
    assert len(out) == 2


# --------------------------------------------------------------------------- #
# TRAP: sentiment has 5 classes -> 3 buckets, Neutral kept (not dropped)
# --------------------------------------------------------------------------- #
def test_bucket_series_collapses_extremes_and_keeps_neutral():
    s = pd.Series(["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"])
    out = sentiment.bucket_series(s)
    assert list(out) == ["Fear", "Fear", "Neutral", "Greed", "Greed"]


def test_bucket_series_unknown_is_nan_not_silent():
    out = sentiment.bucket_series(pd.Series(["Euphoria"]))
    assert pd.isna(out.iloc[0])


def test_build_daily_sentiment_one_row_per_day():
    raw = pd.DataFrame(
        {
            "timestamp": [1, 2, 3],
            "value": [10, 55, 80],
            "classification": ["Extreme Fear", "Neutral", "Greed"],
            # duplicate date must collapse to a single row
            "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
        }
    )
    daily = sentiment.build_daily_sentiment(raw)
    assert daily["date"].is_unique
    assert len(daily) == 2
    assert set(daily.columns) == {"date", "fng_value", "classification", "sentiment"}
    # keep="last" -> the Neutral reading wins for 2024-01-01
    assert str(daily.loc[daily["date"] == "2024-01-01", "sentiment"].iloc[0]) == "Neutral"


# --------------------------------------------------------------------------- #
# Trade enrichment: long/short from `direction`, realized win, leverage proxy
# --------------------------------------------------------------------------- #
def _toy_trades() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "account": ["A", "A", "A", "A"],
            "timestamp_ist": pd.to_datetime(
                ["2024-01-01 23:30", "2024-01-01 08:00", "2024-01-02 10:00", "2024-01-02 12:00"]
            ),
            "direction": ["Open Long", "Open Short", "Close Long", "Open Long"],
            "closed_pnl": [0.0, 0.0, 10.0, -4.0],
            "size_usd": [100.0, 50.0, 120.0, 40.0],
            "start_position": [0.0, 10.0, 20.0, 5.0],
            "execution_price": [2.0, 5.0, 3.0, 8.0],
        }
    )


def test_enrich_trades_flags_and_date():
    out = metrics.enrich_trades(_toy_trades())
    assert out["is_open_long"].tolist() == [True, False, False, True]
    assert out["is_open_short"].tolist() == [False, True, False, False]
    # date is the normalised IST calendar day (23:30 stays on the 1st)
    assert out["date"].dt.day.tolist() == [1, 1, 2, 2]
    # realized = pnl != 0 ; win = pnl > 0
    assert out["is_realized"].tolist() == [False, False, True, True]
    assert out["win"].tolist() == [False, False, True, False]


def test_leverage_proxy_formula_and_zero_position():
    out = metrics.enrich_trades(_toy_trades())
    # row 1: size 100 / (|0|*2) -> inf -> NaN (fresh open, undefined)
    assert pd.isna(out["size_to_position"].iloc[0])
    # row 2: 50 / (10*5=50) = 1.0
    assert out["size_to_position"].iloc[1] == pytest.approx(1.0)


def test_trader_day_win_rate_and_long_share():
    td = metrics.trader_day_table(metrics.enrich_trades(_toy_trades()))
    day2 = td[td["date"] == pd.Timestamp("2024-01-02")].iloc[0]
    # day 2 realized closes: pnl 10 (win) and -4 (loss) -> 1/2
    assert day2["win_rate"] == pytest.approx(0.5)
    # day 1 opens: 1 long, 1 short -> long_share 0.5
    day1 = td[td["date"] == pd.Timestamp("2024-01-01")].iloc[0]
    assert day1["long_share"] == pytest.approx(0.5)


def test_overall_win_rate():
    assert metrics.overall_win_rate(metrics.enrich_trades(_toy_trades())) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# TRAP: merge cardinality — sentiment must be 1:1 on date; rows never fan out
# --------------------------------------------------------------------------- #
def test_align_daily_preserves_rows():
    left = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]), "pnl": [1, 2, 3]}
    )
    daily = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "sentiment": ["Fear", "Greed"]}
    )
    merged = align.align_daily(left, daily)
    assert len(merged) == 3
    assert merged.loc[merged["date"] == "2024-01-01", "sentiment"].tolist() == ["Fear", "Fear"]


def test_align_daily_rejects_duplicated_sentiment():
    left = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "pnl": [1]})
    dup = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-01", "2024-01-01"]), "sentiment": ["Fear", "Greed"]}
    )
    with pytest.raises(ValueError, match="not unique"):
        align.align_daily(left, dup)


def test_coverage_report_counts_missing():
    trades = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    sent = pd.to_datetime(["2024-01-01", "2024-01-03"])
    rep = align.coverage_report(pd.Series(trades), pd.Series(sent))
    assert rep["n_trade_days"] == 3
    assert rep["n_trade_days_without_sentiment"] == 1
    assert rep["missing_dates"] == ["2024-01-02"]


# --------------------------------------------------------------------------- #
# Segmentation + modelling frame
# --------------------------------------------------------------------------- #
def test_label_segments_median_split():
    tbl = pd.DataFrame(
        {
            "account": ["A", "B", "C", "D"],
            "median_trade_size": [10.0, 20.0, 30.0, 40.0],
            "n_trades": [1, 2, 3, 4],
            "pct_profitable_days": [0.1, 0.4, 0.6, 0.9],
        }
    )
    out = segments.label_segments(tbl)
    # median of [10,20,30,40] = 25 -> C,D high ; A,B low
    assert out["risk_segment"].tolist() == [
        "Low notional",
        "Low notional",
        "High notional",
        "High notional",
    ]


def test_cluster_traders_is_seeded_and_deterministic():
    tbl = pd.DataFrame(
        {
            "account": list("ABCDEF"),
            "trades_per_active_day": [10, 12, 200, 220, 11, 210],
            "median_trade_size": [500, 520, 480, 510, 505, 495],
            "win_rate": [0.8, 0.82, 0.6, 0.61, 0.79, 0.62],
            "pct_profitable_days": [0.7, 0.72, 0.4, 0.41, 0.71, 0.42],
            "long_share": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            "avg_daily_pnl": [100, 110, 50, 55, 105, 52],
        }
    )
    a = segments.cluster_traders(tbl, k=2)
    b = segments.cluster_traders(tbl, k=2)
    assert "cluster" in a.columns
    assert a["cluster"].nunique() == 2
    assert a["cluster"].tolist() == b["cluster"].tolist()  # deterministic (seeded)


def test_build_training_frame_next_day_label_and_drops_last():
    panel = pd.DataFrame(
        {
            "account": ["A", "A", "A"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "daily_pnl": [1.0, -1.0, 2.0],
            "fng_value": [30, 50, 70],
            "sentiment": ["Fear", "Neutral", "Greed"],
            "n_trades": [2, 2, 2],
            "volume_usd": [100.0, 100.0, 100.0],
            "avg_trade_size": [50.0, 50.0, 50.0],
            "win_rate": [0.5, 0.5, 0.5],
            "long_share": [0.5, 0.5, 0.5],
        }
    )
    frame = features.build_training_frame(panel)
    # last active day dropped -> 2 rows; labels = sign of NEXT day's pnl
    assert len(frame) == 2
    assert frame["y_next_profitable"].tolist() == [
        0,
        1,
    ]  # next of d1 is -1 (0), next of d2 is +2 (1)
    assert frame["sent_fear"].tolist() == [1, 0]


def test_no_nan_in_training_features():
    panel = pd.DataFrame(
        {
            "account": ["A", "A"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "daily_pnl": [1.0, -1.0],
            "fng_value": [30, 50],
            "sentiment": ["Fear", "Neutral"],
            "n_trades": [2, 2],
            "volume_usd": [100.0, 100.0],
            "avg_trade_size": [50.0, 50.0],
            "win_rate": [np.nan, 0.5],  # should be filled
            "long_share": [np.nan, 0.5],
        }
    )
    frame = features.build_training_frame(panel)
    assert frame[features.FEATURE_COLUMNS].isna().sum().sum() == 0
