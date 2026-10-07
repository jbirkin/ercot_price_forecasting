"""track_record: the per-model summary behind the Live Forecast tab's table."""

import pandas as pd
import pytest

from scripts.dashboard_live import track_record

# Two models over three days. Day 1 is old; days 2 and 3 are the recent window.
SCORES = pd.DataFrame(
    [
        ("2026-10-01", "ridge", 9.0, 999.0, 999.0),
        ("2026-10-01", "gbm", 9.0, 999.0, 999.0),
        ("2026-10-02", "ridge", 10.0, 90.0, 100.0),    # captured 90% of a small day
        ("2026-10-02", "gbm", 14.0, 50.0, 100.0),
        ("2026-10-03", "ridge", 20.0, 500.0, 1000.0),  # captured 50% of a big day
        ("2026-10-03", "gbm", 12.0, 900.0, 1000.0),
    ],
    columns=["day", "model", "mae", "revenue", "best_revenue"],
)


def test_track_record_covers_only_the_most_recent_window_of_days():
    out = track_record(SCORES, window=2)

    assert set(out.index) == {"ridge", "gbm"}
    assert out.loc["ridge", "days"] == 2
    assert out.loc["ridge", "revenue"] == pytest.approx(590.0)       # 90 + 500, not 999
    assert out.loc["ridge", "best_revenue"] == pytest.approx(1100.0)
    assert out.loc["gbm", "mae"] == pytest.approx(13.0)              # mean of 14 and 12


def test_captured_is_the_ratio_of_totals_not_the_mean_of_daily_ratios():
    out = track_record(SCORES, window=2)

    # 590 / 1100 = 0.536. The mean of the daily ratios would be (0.9 + 0.5) / 2 = 0.7,
    # which lets the small day count as much as the big one.
    assert out.loc["ridge", "captured"] == pytest.approx(590 / 1100)
    assert out.loc["gbm", "captured"] == pytest.approx(950 / 1100)
