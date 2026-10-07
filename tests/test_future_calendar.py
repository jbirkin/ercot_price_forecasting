"""The compact horizon calendar: same information as the per-hour block, fewer inputs."""

import numpy as np
import pandas as pd

from src.data import make_synthetic_prices
from src.features import calendar_features
from src.torch_lstm import TorchLSTMForecaster
from src.windowing import compact_calendar, flatten_future_block


def _calendar_block(starts: list[str], horizon: int = 24) -> np.ndarray:
    """(n_windows, horizon, 7) calendar block for horizons beginning at `starts`."""
    rows = [
        calendar_features(pd.date_range(s, periods=horizon, freq="h")).to_numpy()
        for s in starts
    ]
    return np.stack(rows)


def test_compact_calendar_is_first_row_plus_last_hour_weekend_flag():
    # Friday 14:00 runs into Saturday 13:00: weekday at the start, weekend at the end.
    block = _calendar_block(["2025-06-13 14:00", "2025-06-10 00:00"])
    out = compact_calendar(block)

    assert out.shape == (2, 8)
    np.testing.assert_allclose(out[:, :7], block[:, 0, :])
    assert out[0, 6] == 0.0 and out[0, 7] == 1.0   # starts Friday, ends Saturday
    assert out[1, 6] == 0.0 and out[1, 7] == 0.0   # Tuesday throughout


def test_flatten_keeps_forecast_channels_hour_by_hour():
    cal = _calendar_block(["2025-06-13 14:00"])
    fc = np.arange(24, dtype=float).reshape(1, 24, 1)       # a stand-in forecast column
    out = flatten_future_block(np.concatenate([cal, fc], axis=2), n_calendar=7, compact=True)

    assert out.shape == (1, 8 + 24)
    np.testing.assert_allclose(out[0, 8:], np.arange(24))


def test_compact_model_has_a_small_head_and_still_forecasts():
    df = make_synthetic_prices(periods=24 * 12)
    model = TorchLSTMForecaster(lookback=24, epochs=1, hidden=4, future_calendar="compact")
    preds = model.fit(df).predict(24)

    assert model.net.head[0].in_features == 4 + 8   # hidden + summary, not 4 + 24 * 7
    assert preds.shape == (24,) and np.isfinite(preds).all()
