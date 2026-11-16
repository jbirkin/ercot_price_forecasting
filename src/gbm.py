"""Phase 2: gradient-boosted trees over engineered features.

This is the model to beat before any deep learning is worth defending. Tree ensembles
on lag + calendar features are the standard strong baseline for day-ahead price
forecasting, and they train in seconds where the neural models take minutes.

Design note — direct, not recursive. Every feature used here is computable at the
forecast origin for all 24 target hours (lags are >= 24h, calendar features are
deterministic), so the model predicts each future hour independently from origin-time
information. That avoids recursive error compounding and, more importantly, avoids the
leak of feeding predicted prices back in as if they were observed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import PRICE_COL
from .features import calendar_features, lag_features


# Lags must all be >= horizon so that every feature for the forecast block is known at
# the origin. With a 24h horizon, 24/48/168 are all safe.
DEFAULT_LAGS = (24, 48, 168)


def _feature_frame(prices: pd.Series, lags=DEFAULT_LAGS) -> pd.DataFrame:
    """Calendar + lag features only.

    Exogenous columns (load, renewables) are excluded on purpose: their future values
    are not known at a day-ahead origin, and using the realised values would leak.
    """
    return pd.concat(
        [calendar_features(prices.index), lag_features(prices, lags=lags)], axis=1
    )


def future_feature_frame(
    history: pd.Series, horizon: int, lags=DEFAULT_LAGS
) -> pd.DataFrame:
    """Build the feature rows for the `horizon` hours *after* the end of `history`.

    Works by extending the series with NaN placeholders for the future block and
    computing features over the combined index. Because every lag is >= horizon, none
    of the NaN placeholders are ever read — each future row's lags land inside the
    observed history.
    """
    freq = pd.infer_freq(history.index) or "h"
    future_idx = pd.date_range(
        history.index[-1] + pd.tseries.frequencies.to_offset(freq),
        periods=horizon,
        freq=freq,
        tz=history.index.tz,
    )
    extended = pd.concat(
        [history, pd.Series(np.nan, index=future_idx, name=history.name)]
    )
    feats = _feature_frame(extended, lags=lags)
    out = feats.loc[future_idx]
    if out.isna().any().any():
        bad = out.columns[out.isna().any()].tolist()
        raise ValueError(
            f"future features contain NaN ({bad}) — a lag is shorter than the horizon"
        )
    return out


class GBMForecaster:
    """HistGradientBoostingRegressor over calendar + lag features.

    Implements the `Forecaster` protocol from `src.backtest`: fit on the history
    available at an origin, then predict the next `horizon` hours.
    """

    def __init__(
        self,
        lags=DEFAULT_LAGS,
        price_col: str = PRICE_COL,
        max_iter: int = 300,
        learning_rate: float = 0.06,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 1.0,
        random_state: int = 0,
        future_exog: tuple[str, ...] = (),
    ):
        self.lags = lags
        self.price_col = price_col
        self.future_exog = tuple(future_exog)
        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            random_state=random_state,
        )

    def fit(self, history: pd.DataFrame) -> "GBMForecaster":
        prices = history[self.price_col]
        X = _feature_frame(prices, lags=self.lags)
        if self.future_exog:
            X = X.join(history[list(self.future_exog)])
        y = prices
        # Drop the warm-up rows where the longest lag/rolling window is undefined.
        mask = X.notna().all(axis=1) & y.notna()
        if mask.sum() < 50:
            raise ValueError(
                f"only {int(mask.sum())} usable training rows; increase train_days"
            )
        self.model.fit(X[mask], y[mask])
        self._history = prices
        return self

    def predict(self, horizon: int, known_future=None) -> np.ndarray:
        X_future = future_feature_frame(self._history, horizon, lags=self.lags)
        if self.future_exog:
            X_future = X_future.join(known_future[list(self.future_exog)])
            if X_future.isna().any().any():
                raise ValueError("known_future does not cover the forecast hours")
        return self.model.predict(X_future)


class LinearRegressionForecaster:
    """Ridge over the same features — a cheap sanity check sitting between the
    seasonal-naive baselines and the tree ensemble. If the GBM cannot beat ridge on
    these features, the extra capacity is not doing anything."""

    def __init__(
        self,
        lags=DEFAULT_LAGS,
        price_col: str = PRICE_COL,
        alpha: float = 1.0,
        future_exog: tuple[str, ...] = (),
    ):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.lags = lags
        self.price_col = price_col
        self.future_exog = tuple(future_exog)
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, history: pd.DataFrame) -> "LinearRegressionForecaster":
        prices = history[self.price_col]
        X = _feature_frame(prices, lags=self.lags)
        if self.future_exog:
            X = X.join(history[list(self.future_exog)])
        mask = X.notna().all(axis=1) & prices.notna()
        self.model.fit(X[mask], prices[mask])
        self._history = prices
        return self

    def predict(self, horizon: int, known_future=None) -> np.ndarray:
        X_future = future_feature_frame(self._history, horizon, lags=self.lags)
        if self.future_exog:
            X_future = X_future.join(known_future[list(self.future_exog)])
            if X_future.isna().any().any():
                raise ValueError("known_future does not cover the forecast hours")
        return self.model.predict(X_future)
