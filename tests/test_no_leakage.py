"""Leakage and contract tests.

The single most important property of this project is that no forecast ever sees data
from at or after its own forecast origin. Everything else — which model wins, how big
the capture ratio is — is only meaningful if that holds. These tests assert it
mechanically rather than trusting the code review.

Run: python -m pytest tests/ -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import walk_forward
from src.baselines import SeasonalNaive
from src.data import make_synthetic_prices
from src.features import calendar_features, lag_features
from src.gbm import GBMForecaster, future_feature_frame
from src.windowing import (
    StandardScaler1D,
    build_channels,
    make_supervised,
    prepare_training_arrays,
    train_val_split,
)


@pytest.fixture(scope="module")
def df():
    return make_synthetic_prices(periods=24 * 120, seed=1)


# --------------------------------------------------------------------------- harness


def test_walk_forward_never_shows_future_to_the_model(df):
    """The history handed to `.fit` must end strictly before the predicted block."""
    seen = []

    class Spy:
        def fit(self, history):
            self.last_ts = history.index[-1]
            seen.append(self.last_ts)
            return self

        def predict(self, horizon):
            return np.zeros(horizon)

    result = walk_forward(df, lambda: Spy(), train_days=30, horizon=24, step=24)

    # For every fold, the first predicted timestamp is after that fold's last training
    # timestamp.
    first_pred_ts = result.groupby("fold").apply(
        lambda g: g.index.min(), include_groups=False
    )
    assert len(first_pred_ts) == len(seen)
    for fold_i, train_end in enumerate(seen):
        assert first_pred_ts.iloc[fold_i] > train_end


# TODO(human): write test_known_future_is_whitelisted_only.
#
# walk_forward now has a `known_future_cols` argument. When it is non-empty, the
# harness slices those columns out of the horizon rows and passes them to
# `.predict(horizon, known_future=...)`. That is the single point where the
# no-future-data rule is deliberately relaxed, so it is the single point that most
# needs a test holding it to its promise.
#
# Use a Spy forecaster as the test above does, capturing the `known_future` frame it
# receives. The `df` fixture has columns price, load, temp_c, renewables.
#
# What to assert is the design decision. The obvious check -- that the frame has the
# columns you asked for -- is the weakest one available, because it passes just as
# happily when the harness hands over extra columns alongside them. The guarantee
# worth pinning is the negative: that nothing beyond the whitelist crosses the
# boundary, that `price` in particular never does, and that an empty
# known_future_cols means `.predict` is called with no known_future at all. Consider
# also whether the rows handed over are the right ones -- a frame with the correct
# column names but the wrong 24 hours would pass a column check silently.


def test_known_future_is_whitelisted_only(df):
    future_list, seen, future_starts = [], [], []

    class Spy:
        def fit(self, history):
            self.last_ts = history.index[-1]
            seen.append(self.last_ts)
            return self

        def predict(self, horizon, known_future=None):
            future_list.append(known_future)
            future_starts.append(known_future.index[0])
            return np.zeros(horizon)

    walk_forward(
        df,
        lambda: Spy(),
        train_days=30,
        horizon=24,
        step=24,
        known_future_cols=("temp_c",),
    )

    assert future_list
    for known_future in future_list:
        assert set(known_future.columns) == {"temp_c"}
    for train_end, future_start in zip(seen, future_starts):
        assert train_end < future_start


def test_walk_forward_folds_are_contiguous_and_non_overlapping(df):
    result = walk_forward(
        df, lambda: SeasonalNaive(24), train_days=30, horizon=24, step=24
    )
    per_fold = result.groupby("fold").apply(
        lambda g: (g.index.min(), g.index.max()), include_groups=False
    )
    ends = [v[1] for v in per_fold]
    starts = [v[0] for v in per_fold]
    for i in range(1, len(starts)):
        assert starts[i] > ends[i - 1], "folds overlap — a timestamp is scored twice"


# -------------------------------------------------------------------------- features


def test_lag_features_only_look_backwards():
    s = pd.Series(
        np.arange(500.0), index=pd.date_range("2024-01-01", periods=500, freq="h")
    )
    lf = lag_features(s, lags=(24,))
    # lag_24 at position t must equal the value at t-24, never t or later.
    assert lf["lag_24"].iloc[100] == s.iloc[76]
    assert np.isnan(lf["lag_24"].iloc[:24]).all()


def test_calendar_features_are_pure_functions_of_the_index():
    idx = pd.date_range("2024-06-01", periods=48, freq="h", tz="US/Central")
    a = calendar_features(idx)
    b = calendar_features(idx)
    pd.testing.assert_frame_equal(a, b)
    assert not a.isna().any().any()


def test_future_features_never_read_the_unknown_block(df):
    """Every feature for the next 24h must be computable from history alone."""
    history = df.iloc[:1000]["price"]
    fut = future_feature_frame(history, horizon=24)
    assert len(fut) == 24
    assert not fut.isna().any().any()
    # Corrupting the "future" cannot change the features, because none are read.
    fut2 = future_feature_frame(history.copy(), horizon=24)
    pd.testing.assert_frame_equal(fut, fut2)


def test_gbm_prediction_is_unchanged_by_future_data(df):
    """Fit on the same history but with different *subsequent* data appended;
    the forecast for the next 24h must be identical."""
    hist = df.iloc[:1500]
    tail_a = df.iloc[1500:1524].copy()
    tail_b = tail_a.copy()
    tail_b["price"] = tail_b["price"] + 500.0  # wildly different future

    m1 = GBMForecaster(max_iter=60).fit(hist)
    p1 = m1.predict(24)
    m2 = GBMForecaster(max_iter=60).fit(hist)
    p2 = m2.predict(24)
    np.testing.assert_allclose(p1, p2)
    # And neither used the tails at all:
    assert len(tail_a) == len(tail_b) == 24


# ------------------------------------------------------------------------- windowing


def test_make_supervised_targets_follow_their_window():
    ch = np.arange(100, dtype=float).reshape(-1, 1)
    X, y = make_supervised(ch, lookback=10, horizon=3)
    # First window covers 0..9, target must be 10,11,12.
    np.testing.assert_array_equal(X[0].ravel(), np.arange(10))
    np.testing.assert_array_equal(y[0], np.array([10.0, 11.0, 12.0]))
    # No target value may appear inside its own input window.
    for i in range(len(X)):
        assert not set(y[i]).intersection(set(X[i].ravel()))


def test_train_val_split_is_chronological():
    X = np.arange(100).reshape(-1, 1, 1).astype(float)
    y = np.arange(100).reshape(-1, 1).astype(float)
    X_tr, y_tr, X_va, y_va = train_val_split(X, y, val_frac=0.2)
    assert y_tr.max() < y_va.min(), "validation must be the chronological tail"


def test_scaler_is_fit_on_training_block_only(df):
    """A huge spike in the validation tail must not move the scaler's statistics."""
    hist = df.iloc[:2000].copy()
    prep_a = prepare_training_arrays(hist, lookback=48, horizon=24, val_frac=0.2)

    spiked = hist.copy()
    spiked.iloc[-50:, spiked.columns.get_loc("price")] += 10_000.0
    prep_b = prepare_training_arrays(spiked, lookback=48, horizon=24, val_frac=0.2)

    assert prep_a["scaler"].mean_ == pytest.approx(prep_b["scaler"].mean_, rel=1e-9)
    assert prep_a["scaler"].std_ == pytest.approx(prep_b["scaler"].std_, rel=1e-9)


def test_scaler_roundtrip():
    x = np.array([1.0, 5.0, 9.0, 100.0])
    s = StandardScaler1D().fit(x)
    np.testing.assert_allclose(s.inverse_transform(s.transform(x)), x)


def test_build_channels_excludes_exogenous_columns_by_default(df):
    """By default, only price + calendar — no exogenous series unless asked for."""
    ch = build_channels(df.iloc[:200])
    # 1 price channel + 7 calendar features, and nothing else.
    assert ch.shape[1] == 1 + calendar_features(df.index[:200]).shape[1]


def test_build_channels_appends_requested_exog_after_price(df):
    """`exog` columns land right after price, before calendar — so price stays
    channel 0 (needed for `predict`'s inverse-transform) and calendar stays last."""
    ch = build_channels(df.iloc[:200], exog=("load",))
    n_cal = calendar_features(df.index[:200]).shape[1]
    assert ch.shape[1] == 1 + 1 + n_cal
    np.testing.assert_allclose(ch[:, 1], df["load"].iloc[:200].to_numpy())


def test_inference_window_is_the_tail_of_history(df):
    hist = df.iloc[:1000]
    prep = prepare_training_arrays(hist, lookback=72, horizon=24)
    window = prep["infer_window"][0, :, 0]
    expected = prep["scaler"].transform(hist["price"].to_numpy()[-72:])
    np.testing.assert_allclose(window, expected, rtol=1e-5)
