"""score_day: the per-day numbers behind the live track record."""

import numpy as np
import pytest

from src.metrics import score_day

# A six-hour toy day, battery cycling 2 hours each way at 90% efficiency.
ACTUAL = np.array([30.0, 10.0, 20.0, 60.0, 50.0, 40.0])


def test_score_day_pays_the_forecasts_choices_at_actual_prices():
    # This forecast thinks hours 0-1 are cheapest and hours 4-5 dearest.
    forecast = np.array([10.0, 20.0, 30.0, 40.0, 60.0, 50.0])
    out = score_day(ACTUAL, forecast, hours=2, efficiency=0.9)

    # Charges in hours 0,1 at actual 30 + 10 = 40; discharges in hours 4,5 at actual
    # 50 + 40 = 90.  Revenue = 0.9 * 90 - 40.
    assert out["revenue"] == pytest.approx(41.0)
    # Perfect foresight charges in hours 1,2 (10 + 20) and discharges in 3,4 (60 + 50).
    assert out["best_revenue"] == pytest.approx(0.9 * 110 - 30)
    assert out["mae"] == pytest.approx(80 / 6)


def test_a_perfect_forecast_earns_the_best_revenue_with_zero_error():
    out = score_day(ACTUAL, ACTUAL.copy(), hours=2, efficiency=0.9)

    assert out["revenue"] == pytest.approx(out["best_revenue"])
    assert out["mae"] == 0.0
