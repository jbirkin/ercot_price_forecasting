"""Forecast accuracy + economic (battery-dispatch) metrics.

Note: ERCOT prices go negative, so MAPE is unsafe — use MAE/RMSE plus spike
precision/recall, and the dispatch capture ratio for economic value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(pred))))


def rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(pred)) ** 2)))


def spike_precision_recall(
    actual: np.ndarray, pred: np.ndarray, quantile: float = 0.95
) -> dict:
    """Treat hours above the `quantile` of *actual* prices as 'spikes' and score the
    forecast as a spike detector. Spikes are where battery revenue is made and where
    models miss, so this matters more than average error."""
    actual = np.asarray(actual)
    pred = np.asarray(pred)
    thr = np.quantile(actual, quantile)
    true_spike = actual >= thr
    pred_spike = pred >= thr
    tp = int(np.sum(true_spike & pred_spike))
    fp = int(np.sum(~true_spike & pred_spike))
    fn = int(np.sum(true_spike & ~pred_spike))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"threshold": float(thr), "precision": precision, "recall": recall, "f1": f1}


def _daily_dispatch_revenue(
    prices: np.ndarray, signal: np.ndarray, hours: int, efficiency: float
) -> float:
    """Greedy 1-cycle battery: charge in the `hours` cheapest hours by `signal`,
    discharge in the `hours` most expensive, settle at actual `prices`."""
    order = np.argsort(signal)
    charge = order[:hours]
    discharge = order[-hours:]
    return float(efficiency * prices[discharge].sum() - prices[charge].sum())


def dispatch_backtest(
    actual: np.ndarray,
    pred: np.ndarray,
    hours: int = 4,
    efficiency: float = 0.9,
    period: int = 24,
) -> dict:
    """Compare revenue from dispatching off the *forecast* vs. a perfect-foresight
    *oracle* dispatching off actuals, summed over `period`-hour blocks (days).

    Returns realized revenue, oracle revenue, and the capture ratio
    (realized / oracle) — the headline "forecast value" number.
    """
    actual = np.asarray(actual)
    pred = np.asarray(pred)
    n = len(actual) - (len(actual) % period)
    realized = oracle = 0.0
    for i in range(0, n, period):
        a = actual[i : i + period]
        p = pred[i : i + period]
        realized += _daily_dispatch_revenue(a, p, hours, efficiency)
        oracle += _daily_dispatch_revenue(a, a, hours, efficiency)
    capture = realized / oracle if oracle else float("nan")
    return {"realized": realized, "oracle": oracle, "capture_ratio": capture}


def score_day(
    actual: np.ndarray, prediction: np.ndarray, hours: int = 4, efficiency: float = 0.9
) -> dict:
    """Score one model's forecast for one day against the prices that were realised.

    Returns three numbers for the live track record:

        mae           mean absolute error of the forecast, $/MWh
        revenue       what the battery earned acting on the FORECAST: it charges in the
                      forecast's `hours` cheapest hours and discharges in its `hours`
                      dearest, and is paid at the ACTUAL prices
        best_revenue  the same battery acting on the actual prices themselves -- the
                      most that day could have paid (perfect foresight)

    Both revenue figures come from `_daily_dispatch_revenue(prices, signal, ...)`:
    `signal` decides which hours the battery picks, `prices` is what it is paid.
    """
    mae = np.abs(actual - prediction).mean()
    revenue = _daily_dispatch_revenue(
        prices=actual, signal=prediction, hours=hours, efficiency=efficiency
    )
    best_revenue = _daily_dispatch_revenue(
        prices=actual, signal=actual, hours=hours, efficiency=efficiency
    )

    return {"mae": mae, "revenue": revenue, "best_revenue": best_revenue}


def summarize(result: pd.DataFrame) -> dict:
    """Headline metrics from a walk_forward() result frame."""
    a, p = result["actual"].to_numpy(), result["prediction"].to_numpy()
    out = {"mae": mae(a, p), "rmse": rmse(a, p)}
    out.update({f"spike_{k}": v for k, v in spike_precision_recall(a, p).items()})
    out.update({f"dispatch_{k}": v for k, v in dispatch_backtest(a, p).items()})
    return out
