# Project context for Claude Code

This is a **time-series electricity-price forecasting** portfolio project. Goal: a
concrete, resume-grade forecasting project demonstrating scikit-learn + PyTorch +
TensorFlow, walk-forward backtesting, and an energy-market economic evaluation.

It exists to fill a real gap: the owner (an AI Engineer / ex-physicist) has deep
statistical/ML rigor but **no prior time-series *forecasting* project**. This repo is
that project. Keep everything honest and defensible in an interview — no overstated
claims, report results that actually hold.

## What this models

- **Market:** ERCOT (Texas). **Target:** next-day 24h hourly day-ahead hub LMP.
- **Economic framing:** battery storage charges cheap / discharges expensive, so
  forecast accuracy → revenue. We measure that link directly (dispatch backtest vs.
  perfect-foresight oracle).

## Current phase

**Phase 1**: data pipeline + seasonal-naive baselines + walk-forward backtest + metrics.
The harness already runs on synthetic data (`python -m scripts.run_backtest`). See the
status checklist in `README.md` for what's next.

## Working agreements

- **Baselines first.** Every model must beat seasonal-naive under the *same*
  walk-forward backtest. No model is "good" in isolation.
- **No leakage.** Refit (or re-window) per forecast origin; never let future data into
  features. The walk-forward harness in `src/backtest.py` enforces the train/predict split.
- **Prices go negative** in ERCOT — do not use MAPE. Use MAE/RMSE + spike precision/recall.
- **gridstatus APIs drift** — verify endpoint signatures against the installed version
  before trusting `src/data.py`'s real-data path. The synthetic generator is the safe
  default for developing the harness.
- **Honest comparisons.** If gradient boosting beats the LSTM, say so and explain why.

## Conventions

- Python 3.12, std `venv` at `.venv/`.
- `pandas` DataFrames indexed by tz-aware hourly `DatetimeIndex`; price column = `price`.
- A "forecaster" implements the `Forecaster` protocol in `src/backtest.py`:
  `.fit(history: pd.DataFrame)` then `.predict(horizon: int) -> np.ndarray`.
- Heavy deps (torch, tensorflow) are commented in `requirements.txt`; install when you
  reach Phase 3 to keep the base env light.
