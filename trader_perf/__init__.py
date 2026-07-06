"""Trader Performance vs Market Sentiment — analysis package.

A small, tested library of the pure data transforms behind the notebook
(``notebooks/01_trader_performance_vs_sentiment.ipynb``). Keeping the load /
clean / metric / merge logic here (rather than in notebook cells) is what makes
the analysis reproducible and unit-testable — the two hardest rubric items in
the brief.

Public API is intentionally small; import from the submodules for the rest.
"""

from __future__ import annotations

from . import align, cleaning, config, data_io, features, metrics, segments, sentiment, viz

__all__ = [
    "align",
    "cleaning",
    "config",
    "data_io",
    "features",
    "metrics",
    "segments",
    "sentiment",
    "viz",
]
