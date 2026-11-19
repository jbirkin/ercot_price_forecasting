# Project context for Claude Code

This is a **time-series electricity-price forecasting** project: scikit-learn, PyTorch
and TensorFlow models compared under one walk-forward backtest, with an energy-market
economic evaluation. Keep everything honest and defensible: no overstated claims, and
report only results that actually hold.

## What this models

- **Market:** ERCOT (Texas). **Target:** next-day 24h hourly day-ahead hub LMP.
- **Economic framing:** battery storage charges cheap / discharges expensive, so
  forecast accuracy → revenue. We measure that link directly (dispatch backtest vs.
  perfect-foresight oracle).

## Current phase

**Phases 1-4 are complete** (data pipeline, baselines, gradient boosting, LSTM and
temporal CNN, real ERCOT data, miss analysis). **Phase 5 is in progress**: the
dashboard's Backtest tab is built (`scripts/dashboard.py`); the live pipeline has its
fetchers and a next-day forecast script, and still needs a data-refresh script, the
Live Forecast tab and deployment. `README.md` has the status checklist and headline
results; `logbook/README.md` has every experiment.

## Open items

Read `logbook/OPEN.md` at the start of every session. It is the one running list of
everything still open (decisions, experiments, live-job issues, housekeeping). Add new
items there as they come up, and move finished ones to its "Done" section with the
date and commit.

`master` holds the published pipeline, including the known-ahead inputs work that
used to live on `future-covariates` (merged and deleted 2026-11-17, along with its
worktree). Run new experiments on a normal branch in this folder. Do not switch
branches while a backtest is running from it. The `live-data` branch is checked out
as a worktree at `live-data/`, for the live job's outputs; never commit code there.

## Working agreements

- **Baselines first.** Every model must beat seasonal-naive under the *same*
  walk-forward backtest. No model is "good" in isolation.
- **No leakage.** Refit (or re-window) per forecast origin; never let future data into
  features. The walk-forward harness in `src/backtest.py` enforces the train/predict split.
- **Prices go negative** in ERCOT — do not use MAPE. Use MAE/RMSE + spike precision/recall.
- **gridstatus APIs drift** — verify endpoint signatures against the installed version
  before trusting `src/data.py`'s real-data path. The synthetic generator is the safe
  default for developing the harness.
- **Two ERCOT sources.** The yearly archives (`load_ercot_prices`, `load_ercot_load`)
  lag by days to weeks and feed the backtest. ERCOT's Public Data API
  (`load_ercot_recent_prices`, `load_ercot_actual_load`) is current and feeds the live
  job. API prices equal the archive exactly; API load runs about 0.56% above settled
  load, so do not mix the two load sources in one file. When the API skips a day (it
  did for load on 2026-10-30), `scripts/refresh_data.py` fills it from ERCOT's website
  copy of the same report, which matches the API exactly, and keeps it in
  `live-data/backfill/`.
- **Credentials.** The Public Data API needs `ERCOT_API_USERNAME`, `ERCOT_API_PASSWORD`
  and `ERCOT_PUBLIC_API_SUBSCRIPTION_KEY`. Locally they live in `.env` (gitignored;
  load with `set -a && source .env && set +a`); for GitHub Actions they are repository
  secrets. Never print their values or commit them.
- **Honest comparisons.** If gradient boosting beats the LSTM, say so and explain why.

## Conventions

- Python 3.12, std `venv` at `.venv/`. There is no bare `python` on the PATH: run
  things as `.venv/bin/python -m pytest tests/ -q`, `.venv/bin/python -m scripts.<name>`.
  The worktree's `.venv` is a symlink to this one.
- `pandas` DataFrames indexed by tz-aware hourly `DatetimeIndex`; price column = `price`.
- A "forecaster" implements the `Forecaster` protocol in `src/backtest.py`:
  `.fit(history: pd.DataFrame)` then `.predict(horizon: int) -> np.ndarray`. On
  `future-covariates`, `predict` also accepts an optional `known_future` frame.
- Backtest runs write to `results/experiments/<name>/` via `--out`; a full LSTM run is
  about 25-40 minutes on this laptop.

## Response style

- No restating my instructions
- No "about to do" summaries
- No filler or reasoning narration unless I ask
- Straight to the answer
- Use simple visuals where suitable
