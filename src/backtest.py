"""Walk-forward (rolling-origin) backtest harness.

A `Forecaster` is fit on the history available *before* each forecast origin and asked
to predict the next `horizon` hours. The harness steps the origin forward `step` hours
at a time and collects actual-vs-prediction pairs. This is what keeps the evaluation
honest: no future information ever reaches a forecast.
"""
from __future__ import annotations

from typing import Callable, Protocol

import numpy as np
import pandas as pd

from .data import PRICE_COL


class Forecaster(Protocol):
    def fit(self, history: pd.DataFrame) -> "Forecaster": ...

    # `known_future` is passed only when walk_forward is given known_future_cols, so
    # forecasters that do not use it keep the two-argument signature.
    def predict(self, horizon: int) -> np.ndarray: ...


ForecasterFactory = Callable[[], Forecaster]


def walk_forward(
    df: pd.DataFrame,
    forecaster_factory: ForecasterFactory,
    train_days: int = 60,
    horizon: int = 24,
    step: int = 24,
    expanding: bool = False,
    price_col: str = PRICE_COL,
    known_future_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Run a rolling-origin backtest.

    Args:
        df: hourly DataFrame, tz-aware DatetimeIndex, containing `price_col`.
        forecaster_factory: returns a *fresh* forecaster each origin (avoids leakage
            across folds).
        train_days: size of the training window in days.
        horizon: hours to forecast at each origin (24 = next-day curve).
        step: hours to advance the origin between folds.
        expanding: if True, training window grows from the start instead of rolling.
        known_future_cols: columns of the horizon rows a forecaster is allowed to see,
            passed to `.predict` as `known_future`. This is the one place the
            no-future-data rule is relaxed, and it is relaxed by whitelist: a column
            qualifies only if its value is genuinely published before the origin
            (calendar encodings, a day-ahead weather forecast). Never the target, and
            never an actual whose settled value arrives later. Empty by default, in
            which case `.predict` is called with the horizon alone and no forecaster
            can see anything beyond the origin.

    Returns:
        DataFrame indexed by timestamp with columns: `actual`, `prediction`, `fold`.
    """
    if price_col in known_future_cols:
        raise ValueError(
            f"{price_col!r} cannot appear in known_future_cols: it is the target, so "
            "its future values are exactly what the model is being asked to predict. "
            "Whitelisting it would hand every forecaster perfect foresight and "
            "produce a backtest that cannot be reproduced in production."
        )

    df = df.sort_index()
    n = len(df)
    train_hours = train_days * 24

    rows = []
    fold = 0
    origin = train_hours
    while origin + horizon <= n:
        start = 0 if expanding else origin - train_hours
        history = df.iloc[start:origin]
        future = df.iloc[origin : origin + horizon]

        model = forecaster_factory().fit(history)
        if known_future_cols:
            preds = np.asarray(
                model.predict(horizon, known_future=future[list(known_future_cols)])
            )
        else:
            preds = np.asarray(model.predict(horizon))
        if preds.shape[0] != horizon:
            raise ValueError(
                f"forecaster returned {preds.shape[0]} values, expected {horizon}"
            )

        rows.append(
            pd.DataFrame(
                {"actual": future[price_col].to_numpy(), "prediction": preds, "fold": fold},
                index=future.index,
            )
        )
        fold += 1
        origin += step

    if not rows:
        raise ValueError("not enough data for one fold; reduce train_days or horizon")
    return pd.concat(rows)
