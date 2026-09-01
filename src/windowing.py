"""Sequence windowing + scaling shared by the deep-learning forecasters.

The neural models (PyTorch LSTM, TF temporal CNN) both consume the same thing: a
sliding window of the recent past mapped to the next `horizon` hours. Keeping that
construction in one place means the two frameworks are compared on *identical* inputs,
so any difference in the backtest is a difference in the model rather than in the
data prep.

Leakage rules enforced here:
  * Windows are built only from rows at or before the window's own end. The target
    block is strictly after it.
  * Scaling statistics are computed on the training slice **only** and then applied to
    validation/inference. `StandardScaler1D.fit` is never called on future data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import PRICE_COL
from .features import calendar_features


@dataclass
class StandardScaler1D:
    """Minimal mean/std scaler. Kept local so the DL modules don't pull in sklearn
    just for this, and so it is obvious what statistics were fit on what."""

    mean_: float = 0.0
    std_: float = 1.0

    def fit(self, x: np.ndarray) -> "StandardScaler1D":
        x = np.asarray(x, dtype=np.float64)
        self.mean_ = float(np.nanmean(x))
        std = float(np.nanstd(x))
        # Guard against a constant window; std=0 would produce inf/nan downstream.
        self.std_ = std if std > 1e-8 else 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean_) / self.std_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) * self.std_ + self.mean_


def build_channels(
    df: pd.DataFrame, price_col: str = PRICE_COL, exog: tuple[str, ...] = ()
) -> np.ndarray:
    """Stack the per-hour input channels into an (n_hours, n_channels) array.

    Channel 0 is always the (unscaled) price. Any names in `exog` are appended next,
    in order, still unscaled here — scaling happens in `prepare_training_arrays`. The
    rest are calendar encodings, deterministic functions of the timestamp and therefore
    known for future hours without leaking anything.

    `exog` is for *past* values of a series only (e.g. historical load). At a genuine
    day-ahead forecast origin, a future exogenous value is not directly observed —
    only ERCOT's published forecast of it, which this project does not ingest — so
    nothing here should be asked to supply exogenous values beyond the input window.
    """
    cal = calendar_features(df.index)
    price = df[price_col].to_numpy(dtype=np.float64).reshape(-1, 1)
    extra = [df[c].to_numpy(dtype=np.float64).reshape(-1, 1) for c in exog]
    return np.hstack([price, *extra, cal.to_numpy(dtype=np.float64)])


def make_supervised(
    channels: np.ndarray,
    lookback: int,
    horizon: int,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Slide a (lookback -> horizon) window over `channels`.

    Args:
        channels: (n_hours, n_channels); channel 0 must be the target series.
        lookback: input window length in hours.
        horizon: number of hours to predict.
        stride: hop between consecutive windows.

    Returns:
        X: (n_windows, lookback, n_channels)
        y: (n_windows, horizon)  — the target channel over the block *after* each window.
    """
    n = channels.shape[0]
    if n < lookback + horizon:
        raise ValueError(
            f"need >= {lookback + horizon} hours to build one window, got {n}"
        )
    starts = np.arange(0, n - lookback - horizon + 1, stride)
    X = np.stack([channels[s : s + lookback] for s in starts])
    y = np.stack([channels[s + lookback : s + lookback + horizon, 0] for s in starts])
    return X, y


def train_val_split(
    X: np.ndarray, y: np.ndarray, val_frac: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chronological split — the validation block is the *tail*, never a random sample.

    Random splitting would put windows from after the validation origin into training,
    which is the classic time-series leak.
    """
    n = X.shape[0]
    n_val = max(1, int(round(n * val_frac)))
    if n_val >= n:
        n_val = max(1, n // 5)
    cut = n - n_val
    return X[:cut], y[:cut], X[cut:], y[cut:]


def prepare_training_arrays(
    history: pd.DataFrame,
    lookback: int,
    horizon: int,
    val_frac: float = 0.15,
    price_col: str = PRICE_COL,
    exog: tuple[str, ...] = (),
) -> dict:
    """Full prep for one forecast origin: channels -> windows -> chronological split
    -> scaling fit on the training block only.

    Returns a dict with scaled arrays, the fitted price scaler (needed to invert
    predictions), and the final input window for inference at this origin.
    """
    channels = build_channels(history, price_col=price_col, exog=exog)

    # Fit on the training portion only. The cut point is computed on the raw hour axis
    # so it matches the window split below.
    n_hours = channels.shape[0]
    n_windows_est = max(1, n_hours - lookback - horizon + 1)
    n_val_windows = max(1, int(round(n_windows_est * val_frac)))
    train_hour_cut = max(lookback + horizon, n_hours - n_val_windows)

    # Scaled columns are price (0) plus one per exog name; calendar columns are
    # never touched since the loop below only visits `cols_to_scale`.
    cols_to_scale = list(range(len(exog) + 1))
    scalers = []
    scaled = channels.copy()
    for col in cols_to_scale:
        s = StandardScaler1D().fit(channels[:train_hour_cut, col])
        scalers.append(s)
        scaled[:, col] = s.transform(channels[:, col])

    X, y = make_supervised(scaled, lookback=lookback, horizon=horizon)
    X_tr, y_tr, X_va, y_va = train_val_split(X, y, val_frac=val_frac)

    # The window used to actually forecast from this origin: the final `lookback`
    # hours of history, scaled with the same statistics.
    infer_window = scaled[-lookback:][None, ...]

    return {
        "X_train": X_tr.astype(np.float32),
        "y_train": y_tr.astype(np.float32),
        "X_val": X_va.astype(np.float32),
        "y_val": y_va.astype(np.float32),
        "infer_window": infer_window.astype(np.float32),
        "scalers": scalers,
        "scaler": scalers[
            0
        ],  # price scaler, kept under the old name for callers that invert predictions
        "n_channels": channels.shape[1],
    }
