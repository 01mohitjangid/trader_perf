"""Bonus: next-day trader-profitability model.

We frame the bonus as a supervised classification: given a trader's behaviour
*today* plus the market sentiment *today*, will their **next active trading day**
be profitable (daily PnL > 0)?

Features are strictly information available at end-of-day *t*; the label is the
sign of daily PnL on the trader's next active day (t+1 in their own calendar).
The split is time-ordered (no leakage), and every estimator is seeded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

FEATURE_COLUMNS: list[str] = [
    "fng_value",
    "n_trades",
    "volume_usd",
    "avg_trade_size",
    "win_rate",
    "long_share",
    "daily_pnl",
    "sent_fear",
    "sent_greed",
]


def build_training_frame(
    trader_day_sent: pd.DataFrame,
) -> pd.DataFrame:
    """From a sentiment-merged trader-day panel, build (features, target) rows.

    Target ``y_next_profitable`` = 1 if the trader's *next* active day has
    ``daily_pnl > 0``. The final active day per trader is dropped (no label).
    """
    df = trader_day_sent.sort_values(["account", "date"]).copy()

    # Drop trader-days with no sentiment reading (a handful of uncovered calendar
    # days) — they cannot carry the sentiment features and would inject NaNs.
    df = df[df["sentiment"].notna()].copy()

    # One-hot the sentiment bucket (Neutral is the reference level). Comparisons
    # against a nullable/categorical dtype can yield NA, so make the cast null-safe.
    sent = df["sentiment"].astype("string")
    df["sent_fear"] = sent.eq("Fear").fillna(False).astype("int8")
    df["sent_greed"] = sent.eq("Greed").fillna(False).astype("int8")

    df["win_rate"] = df["win_rate"].fillna(0.0)
    df["long_share"] = df["long_share"].fillna(0.5)

    # Next active day's outcome, within each trader.
    df["next_pnl"] = df.groupby("account", observed=True)["daily_pnl"].shift(-1)
    df["y_next_profitable"] = (df["next_pnl"] > 0).astype("int8")
    df = df[df["next_pnl"].notna()].copy()

    keep = ["account", "date", *FEATURE_COLUMNS, "y_next_profitable"]
    return df.loc[:, keep].reset_index(drop=True)


def train_next_day_model(train_frame: pd.DataFrame, test_size: float = 0.3) -> dict:
    """Fit a seeded logistic-regression + random-forest with a time-ordered split.

    Returns a dict of metrics for both models plus the majority-class baseline,
    so the write-up can state whether sentiment+behaviour beats "always guess the
    common outcome".
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = train_frame.sort_values("date").reset_index(drop=True)
    split = int(len(df) * (1 - test_size))
    train, test = df.iloc[:split], df.iloc[split:]

    x_train, y_train = train[FEATURE_COLUMNS], train["y_next_profitable"]
    x_test, y_test = test[FEATURE_COLUMNS], test["y_next_profitable"]

    baseline_class = int(y_train.mode().iloc[0])
    baseline_acc = float((y_test == baseline_class).mean())

    logit = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE),
    )
    forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )

    results: dict = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_positive_rate": float(y_test.mean()),
        "baseline_class": baseline_class,
        "baseline_accuracy": baseline_acc,
        "models": {},
        "feature_importance": {},
    }

    for name, model in (("logistic_regression", logit), ("random_forest", forest)):
        model.fit(x_train, y_train)
        proba = model.predict_proba(x_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        # AUC needs both classes present in the test window.
        auc = float(roc_auc_score(y_test, proba)) if y_test.nunique() > 1 else float("nan")
        results["models"][name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "roc_auc": auc,
        }

    importances = getattr(forest, "feature_importances_", None)
    if importances is not None:
        order = np.argsort(importances)[::-1]
        results["feature_importance"] = {FEATURE_COLUMNS[i]: float(importances[i]) for i in order}
    return results
