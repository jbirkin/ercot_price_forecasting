import src.windowing
from src.backtest import walk_forward
from src.data import make_synthetic_prices
from src.refit import PeriodicRefit
from src.torch_lstm import TorchLSTMForecaster


def test_reused_model_builds_calendar_for_the_day_being_forecast(monkeypatch):
    df = make_synthetic_prices(periods=24 * 14)

    calendar_starts = []
    real = src.windowing.build_future_channels

    def spy(frame, future_exog=()):
        if len(frame) == 24:
            calendar_starts.append(frame.index[0])
        return real(frame, future_exog=future_exog)

    monkeypatch.setattr(src.windowing, "build_future_channels", spy)

    factory = PeriodicRefit.factory(
        lambda: TorchLSTMForecaster(lookback=24, epochs=1, hidden=4),
        refit_every=3,
        horizon=24,
    )

    result = walk_forward(df, factory, train_days=10, horizon=24, step=24)

    forecast_starts = [g.index.min() for _, g in result.groupby("fold")]

    assert len(forecast_starts) > 1
    assert calendar_starts == forecast_starts
