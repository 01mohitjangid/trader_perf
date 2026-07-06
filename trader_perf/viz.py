"""Plot styling + save helpers.

Uses the non-interactive ``Agg`` backend so the notebook runs head-less under
``nbconvert`` (the reproducibility gate) without a display. Every figure is
saved to ``outputs/figures`` so the README can embed them.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: safe for nbconvert / CI
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from . import config  # noqa: E402

# A calm, colour-blind-safe palette mapped to sentiment meaning.
SENTIMENT_COLORS = {"Fear": "#c1666b", "Neutral": "#8d99ae", "Greed": "#4d908e"}


def set_style() -> None:
    """Apply a consistent, readable theme for every chart in the notebook."""
    sns.set_theme(context="notebook", style="whitegrid", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 110,
            "figure.autolayout": True,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def savefig(fig: plt.Figure, name: str) -> Path:
    """Save *fig* as a PNG under ``outputs/figures`` and return its path."""
    config.ensure_output_dirs()
    path = config.FIG_DIR / (name if name.endswith(".png") else f"{name}.png")
    fig.savefig(path, bbox_inches="tight")
    return path


def save_table(df, name: str) -> Path:
    """Persist a results table as CSV under ``outputs/tables`` and return path."""
    config.ensure_output_dirs()
    path = config.TABLE_DIR / (name if name.endswith(".csv") else f"{name}.csv")
    df.to_csv(path, index=False)
    return path
