"""Seasonal-naive baselines. Every learned model must beat these under the same
walk-forward backtest, or it isn't earning its keep.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PRICE_COL


class SeasonalNaive:
    """Forecast h-step-ahead as the value `season` hours earlier.

    season=24  -> "same hour yesterday"
    season=168 -> "same hour last week"
    """

    def __init__(self, season: int = 24, price_col: str = PRICE_COL):
        self.season = season
        self.price_col = price_col

    def fit(self, history: pd.DataFrame) -> "SeasonalNaive":
        self.history_ = history[self.price_col].to_numpy()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        season = self.season
        if len(self.history_) < season:
            raise ValueError(f"need >= {season} history points, got {len(self.history_)}")
        base = self.history_[-season:]
        reps = int(np.ceil(horizon / season))
        return np.tile(base, reps)[:horizon]
