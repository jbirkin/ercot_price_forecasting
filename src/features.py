"""Feature engineering for price forecasting.

Used from Phase 2 onward (the gradient-boosting and DL models). Baselines need no
features. Every feature here must be computable from information available *before*
the forecast origin — no leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PRICE_COL


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Cyclical calendar encodings + weekend flag."""
    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()
    month = index.month.to_numpy()
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "month_sin": np.sin(2 * np.pi * month / 12),
            "month_cos": np.cos(2 * np.pi * month / 12),
            "is_weekend": (dow >= 5).astype(float),
        },
        index=index,
    )


def lag_features(prices: pd.Series, lags=(24, 48, 168)) -> pd.DataFrame:
    """Lagged prices and rolling stats. Lags >= 24h so they're known at a
    day-ahead forecast origin."""
    out = {f"lag_{l}": prices.shift(l) for l in lags}
    out["roll_mean_24"] = prices.shift(24).rolling(24).mean()
    out["roll_std_24"] = prices.shift(24).rolling(24).std()
    out["roll_mean_168"] = prices.shift(24).rolling(168).mean()
    return pd.DataFrame(out, index=prices.index)


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Assemble the full feature matrix. Expects `price` and (optionally)
    `load`/`renewables` columns. Adds net_load when both are present."""
    feats = [calendar_features(df.index), lag_features(df[PRICE_COL])]
    if {"load", "renewables"}.issubset(df.columns):
        net_load = (df["load"] - df["renewables"]).rename("net_load")
        feats.append(net_load.to_frame())
    return pd.concat(feats, axis=1)
