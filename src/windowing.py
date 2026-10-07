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


def build_future_channels(
    df: pd.DataFrame, future_exog: tuple[str, ...] = ()
) -> np.ndarray:
    """Stack the per-hour channels that are KNOWN AHEAD OF TIME, (n_hours, n_channels).

    This is the counterpart to build_channels, and the distinction is about when a
    value becomes knowable rather than what it measures. Calendar encodings are
    deterministic functions of the timestamp, so tomorrow's are available today. A
    published forecast (`temp_c_fc`, the day-ahead weather vintage) is likewise in
    hand at a day-ahead origin, even though tomorrow's *observed* temperature is not.

    Anything whose future value is only knowable after the fact -- price itself,
    actual load, observed temperature -- must NOT appear here. Putting one in would
    be leakage of the most damaging kind: the backtest would improve and production
    would not, because the column simply would not exist at a real origin.

    Calendar comes first, then any `future_exog` names in order, matching the
    price-then-exog ordering build_channels uses.
    """
    cal = calendar_features(df.index).to_numpy(dtype=np.float64)
    extra = [df[c].to_numpy(dtype=np.float64).reshape(-1, 1) for c in future_exog]
    return np.hstack([cal, *extra]) if extra else cal


def make_future_windows(
    future_channels: np.ndarray, lookback: int, horizon: int, stride: int = 1
) -> np.ndarray:
    """Known-ahead channels for each window's HORIZON, (n_windows, horizon, n_chan).

    The counterpart to make_supervised: where that produces the inputs a window reads
    and the prices it must predict, this produces what was already knowable about the
    hours being predicted -- calendar, and any published forecast.

    Row alignment with `y` is the whole substance of this function, and it fails
    silently when wrong. Slicing from `s` instead of `s + lookback` yields the
    lookback period's values, which the model can already infer from its own inputs;
    being one window out pairs each note with a neighbouring window's hours. Both
    produce correctly shaped arrays that train to a quietly worse result, so matching
    shapes are not evidence of correct alignment.

    It walks the series with the same `starts` as make_supervised deliberately: the
    two must emit the same number of windows in the same order, or every window would
    carry the wrong hours' information.
    """
    n = future_channels.shape[0]
    starts = np.arange(0, n - lookback - horizon + 1, stride)
    blocks = [future_channels[s + lookback : s + lookback + horizon] for s in starts]
    return np.stack(blocks)


def compact_calendar(cal_block: np.ndarray) -> np.ndarray:
    """Summarise each window's horizon calendar in a few numbers per window.

    `cal_block` is (n_windows, horizon, n_calendar): for every window, the calendar
    features of each of its forecast hours, in the column order `calendar_features`
    emits -- hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, is_weekend.

    The hours of a horizon are consecutive, so every row after the first follows from
    the first by counting. The one thing the first row cannot say is whether the
    block crosses midnight into a different kind of day, so the summary is the first
    hour's full calendar row followed by the LAST hour's is_weekend flag.

    Returns (n_windows, n_calendar + 1).
    """
    return np.concatenate([cal_block[:, 0, :], cal_block[:, -1, -1:]], axis=1)


def flatten_future_block(
    x_future: np.ndarray, n_calendar: int, compact: bool = False
) -> np.ndarray:
    """Flatten (n_windows, horizon, n_channels) to one row per window for the head.

    With `compact`, the calendar channels are replaced by `compact_calendar`'s
    summary; any published-forecast channels after them are kept hour by hour, since
    those genuinely differ from one forecast hour to the next.
    """
    n = x_future.shape[0]
    if not compact:
        return x_future.reshape(n, -1)
    cal = compact_calendar(x_future[:, :, :n_calendar])
    rest = x_future[:, :, n_calendar:].reshape(n, -1)
    return np.concatenate([cal, rest], axis=1).astype(x_future.dtype)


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
    future_exog: tuple[str, ...] = (),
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

    # Known-ahead block: calendar encodings first, then any future_exog columns. Only
    # the latter are scaled -- calendar encodings are already bounded sin/cos pairs and
    # a 0/1 flag, so standardising them would distort a deliberate encoding.
    future_channels = build_future_channels(history, future_exog=future_exog)
    n_cal = future_channels.shape[1] - len(future_exog)
    future_scalers = []
    scaled_future = future_channels.copy()
    for col in range(n_cal, future_channels.shape[1]):
        s_fut = StandardScaler1D().fit(future_channels[:train_hour_cut, col])
        future_scalers.append(s_fut)
        scaled_future[:, col] = s_fut.transform(future_channels[:, col])

    F = make_future_windows(scaled_future, lookback=lookback, horizon=horizon)
    # Split through train_val_split rather than recomputing the cut: reusing the same
    # function is what guarantees F lines up with X and y window for window.
    F_tr, _, F_va, _ = train_val_split(F, y, val_frac=val_frac)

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
        # Known-ahead block. Empty future_exog still yields the calendar channels,
        # which the model can use even with no published forecast available.
        "X_future_train": F_tr.astype(np.float32),
        "X_future_val": F_va.astype(np.float32),
        "future_scalers": future_scalers,
        "n_future_channels": future_channels.shape[1],
        "n_future_calendar": n_cal,
    }
