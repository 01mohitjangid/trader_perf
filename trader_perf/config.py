"""Project-wide paths and constants.

All paths are derived from ``__file__`` so they are **independent of the current
working directory** — the notebook, the tests, and the Streamlit app all resolve
the same absolute locations whether they are run from the repo root or from
``notebooks/``. This removes a whole class of "works on my machine" repro bugs.
"""

from __future__ import annotations

from pathlib import Path

# repo root = one level above this package directory
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
PROCESSED_DIR: Path = DATA_DIR / "processed"  # parquet caches (git-ignored)

RAW_TRADES_CSV: Path = DATA_DIR / "historical_data.csv"
RAW_SENTIMENT_CSV: Path = DATA_DIR / "fear_greed_index.csv"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIG_DIR: Path = OUTPUTS_DIR / "figures"
TABLE_DIR: Path = OUTPUTS_DIR / "tables"

# Reproducibility: one seed for every stochastic step (models, clustering, splits).
RANDOM_STATE: int = 42

# --- Sentiment bucketing (see brief "Fear / Greed" vs the raw 5 classes) --------
# The raw Fear & Greed index has FIVE classes. The brief frames the analysis as
# "Fear vs Greed", so we collapse the extremes into their parent bucket and keep
# Neutral as its own explicit bucket (never silently dropped).
SENTIMENT_BUCKET: dict[str, str] = {
    "Extreme Fear": "Fear",
    "Fear": "Fear",
    "Neutral": "Neutral",
    "Greed": "Greed",
    "Extreme Greed": "Greed",
}
# Ordered for consistent plotting / categorical dtype.
SENTIMENT_ORDER: list[str] = ["Fear", "Neutral", "Greed"]
SENTIMENT_ORDER_5: list[str] = [
    "Extreme Fear",
    "Fear",
    "Neutral",
    "Greed",
    "Extreme Greed",
]

# --- Direction semantics (long/short lives in `direction`, not `side`) ----------
OPEN_LONG = "Open Long"
OPEN_SHORT = "Open Short"
CLOSE_LONG = "Close Long"
CLOSE_SHORT = "Close Short"


def ensure_output_dirs() -> None:
    """Create the output + cache directories if they do not exist (idempotent)."""
    for d in (PROCESSED_DIR, FIG_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
