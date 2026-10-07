# ERCOT Price Forecasting + Battery Dispatch Backtest

Forecast high-frequency electricity prices (ERCOT day-ahead nodal/hub LMP) and
quantify, via backtest, how forecast quality drives battery storage revenue.

Portfolio project mirroring the responsibilities of an energy-market price-forecasting
data-science role: feature engineering for nodal prices, training/evaluating
forecasting models, walk-forward backtesting, forecast-miss diagnosis, and a
battery-dispatch economic backtest.

## Why ERCOT

Texas is the largest battery auto-bidding market, and ERCOT publishes free
high-frequency nodal/hub prices, load, and generation data. Battery revenue is made
by charging in cheap hours and discharging in expensive ones — so a better price
forecast directly translates to more revenue, which this project measures explicitly.

## Approach

Target: **next-day 24-hour hourly price curve** for one hub (e.g. `HB_HOUSTON`).
This is exactly what battery day-ahead bidding consumes.

Models, baseline → ML → DL (each compared honestly under the same backtest):

| Stage | Framework | Model |
|-------|-----------|-------|
| Baseline | numpy/pandas | Seasonal-naive (same hour yesterday / last week) |
| ML | **scikit-learn** | Gradient boosting on engineered features |
| DL | **PyTorch** | LSTM/GRU multi-horizon |
| DL | **TensorFlow/Keras** | 1-D temporal CNN (architecture comparison) |

> Honest note: on tabular-ish price data, gradient boosting often beats LSTMs.
> Report what actually wins — a credible negative result beats a rigged DL victory.

### Key predictive signals (features)
- Calendar: hour, day-of-week, month, holidays
- Price lags: t-24h, t-168h, rolling stats
- **Net load = load − renewables** (biggest driver of ERCOT price spikes)
- System load + load forecast, wind/solar generation, fuel mix

### Evaluation
- **Walk-forward / rolling-origin backtest** (no leakage)
- Metrics: MAE, RMSE, **price-spike precision/recall** (prices can go negative — avoid MAPE)
- **Battery-dispatch backtest**: greedy charge/discharge off the forecast, measure
  realized revenue vs. a perfect-foresight oracle (the "capture ratio")
- **Forecast-miss diagnosis**: largest errors cluster on scarcity/ramp events


## Results

Real ERCOT data (`data/ercot.parquet`, 2024-01-01 to 2025-12-31, hourly): **640
folds**, 90-day rolling training window, 24-hour horizon. Every model sees identical
folds. Full experiment history and per-model diagnosis lives in `logbook/README.md`;
this table is the headline snapshot (`results/model_comparison.csv`).

| Model | MAE | RMSE | Spike recall | Capture ratio | Skill vs naive | Fit time |
|---|---|---|---|---|---|---|
| **seasonal-naive 24h** | **11.55** | 49.88 | 0.458 | **0.803** | 0% (reference) | 0.1s |
| seasonal-naive 168h | 14.51 | 53.38 | 0.296 | 0.793 | −25.7% | 0.1s |
| ridge | 13.15 | 41.17 | 0.358 | 0.839 | −13.9% | 4s |
| gradient boosting | 12.79 | 43.00 | 0.469 | 0.732 | −10.7% | 598s |
| PyTorch LSTM | 12.59 | **39.45** | 0.246 | 0.718 | −9.0% | 1823s |
| TF temporal CNN | 13.97 | 41.85 | 0.126 | 0.345 | −21.0% | 3081s |

*Skill vs naive = MAE improvement over the better seasonal-naive baseline. Capture
ratio = battery dispatch revenue realised from the forecast, as a fraction of a
perfect-foresight oracle.*

*Reproducibility caveat: re-running this backtest reproduces five of these six rows
bit-for-bit. The TF temporal CNN row does not: it was produced before `src/tf_tcn.py`
enabled op-level determinism, so it is one draw rather than a fixed property of the
architecture (2026-09-15 logbook entry). The code is now deterministic across runs, but
this row has not been regenerated since.*

### What actually happened

**Every built model loses to doing nothing.** "Same hour yesterday" is not a strawman
baseline here — it beats ridge, gradient boosting, and both neural nets on MAE, and it
beats everything except ridge on capture ratio. The LSTM comes closest (9% worse on
MAE) and does win on RMSE, meaning it avoids the single largest misses better than
naive does, but that doesn't translate into more realized battery revenue.

**This is a live, ongoing investigation, not a shipped result.** Two follow-up
experiments on the LSTM are logged in detail in `logbook/README.md`: feeding it past
system load as an extra input (a wash on MAE, but a real, diagnosed failure mode — one
training window containing a single freak $2,215 spike taught the model a spurious
"this load level implies a mega-spike" rule that misfired on an ordinary high-load day
weeks later) and a spike-weighted training loss (a clear net loss across all 640
folds — reweighting the objective made the model more conservative everywhere without
creating any new information about when spikes actually happen). The current line of
work is testing whether a training window spanning more than one extreme event fixes
the load-overfit failure mode.

**Not-quite-identical treatment:** the classical models refit at every origin; the two
neural models refit every 14 origins (see `src/refit.py`). That is conservative for the
DL side — fewer refits means staler weights — but it is not an identical protocol, and
the DL numbers would likely improve slightly under per-origin refitting.

### Where the error lives (`scripts/analyze_misses.py`, real data)

Averages hide everything that matters in this market. For the LSTM:

- **18% of all absolute error comes from the worst 1% of hours**; 34% from the worst
  5%. Forecast quality is a story about a handful of scarcity hours, not about the mean.
- **Spike recall 0.246 at precision 0.353** — on real data the model misses most real
  spikes rather than crying wolf; it is conservative, not trigger-happy.
- **When it misses a spike, it is usually blind, not late: 82% of missed spikes had no
  spike predicted within ±3 hours**, only 18% were near misses. MSE training gives the
  model no reason to react early to a spike it has never been shown a comparable
  precedent for.
- **48% of total error sits in the six evening-peak hours, 16:00–21:00** (a quarter of
  the day) — hour 19 alone carries 13%. This is ERCOT's real duck-curve pattern (solar drops off, demand is
  still high); the synthetic generator used earlier in the project did not reproduce it.
- **Peaks are systematically under-predicted.** On the worst day (2024-05-08) the
  actual peak hit $2,215.08/MWh against a forecast of $70.97 — an underprediction of
  over $2,100. That is the expected behaviour of an MSE-trained model on a heavy right
  tail (the loss function pays it to regress to the mean), and a spike-weighted loss
  has since been tried and found not to fix it (see logbook).

![error by model](results/error_by_model.png)
![error by hour](results/error_by_hour.png)
![forecast examples](results/forecast_examples.png)

## Status

- [x] Phase 0 — project scaffold
- [x] Phase 1 — data pipeline + baselines + walk-forward backtest + metrics
- [x] Phase 2 — scikit-learn gradient boosting + ridge + feature engineering
- [x] Phase 3 — PyTorch LSTM + TensorFlow dilated temporal CNN
- [x] Phase 4 — real ERCOT data pull + forecast-miss writeup
- [ ] Phase 5 — Plotly Dash dashboard and live forecast (both tabs built and the daily
      forecast job running since 2026-10-07; public deployment pending)

### Live forecast

A GitHub Actions job (`.github/workflows/daily_forecast.yml`) runs every morning at
12:00 UTC, hours before ERCOT's day-ahead market for the next day closes at 10:00
Central. It refreshes prices, load and temperature from current sources, retrains
seasonal-naive, ridge, gradient boosting and the LSTM on the last 90 days, forecasts
tomorrow's 24 hourly prices, and scores earlier forecasts once their real prices have
published. Results go to the `live-data` branch, which the dashboard's Live Forecast
tab reads. Each forecast is written before the prices it predicts exist.

All six forecasters run under one harness and are compared on identical folds:

```bash
python -m scripts.run_models --quick      # fast smoke run, synthetic data
python -m scripts.run_models --real       # full backtest, real cached ERCOT data
python -m scripts.plot_results            # figures from the saved run
python -m pytest tests/ -q                # leakage, loss-function, and data tests
```

The backtest harness also runs **out of the box on synthetic data** (no network
needed), which is what the smoke test and CI use:

```bash
python -m scripts.run_backtest          # synthetic data, baselines
```

Real ERCOT data is pulled via `gridstatus` and cached locally
(`python -m scripts.pull_data`, see `src/data.py`); the Results table above and the
`logbook/` are all real-data runs.

## Data sources

- **Prices and load:** ERCOT (Electric Reliability Council of Texas) public market data,
  fetched through [`gridstatus`](https://github.com/gridstatus/gridstatus) and ERCOT's
  Public Data API. ERCOT does not guarantee the accuracy of analyses built on its data,
  and nothing here is endorsed by ERCOT.
- **Temperature:** [Weather data by Open-Meteo.com](https://open-meteo.com/), licensed
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The values are used
  as published for one Houston grid point; where the day-ahead forecast archive has
  gaps, they are filled with observed temperature (see the logbook).

## How this was built

This project was built in collaboration with Claude, Anthropic's AI coding assistant,
used as a pair programmer and tutor. The questions asked, the experiments chosen and the
conclusions drawn are mine. The assistant wrote much of the scaffolding; I wrote and
tested selected functions myself as a way of learning the methods, and reviewed the
rest. Commits made this way carry a `Co-Authored-By` line.

## Licence

Code is released under the MIT licence (see `LICENSE`). The data belongs to its
sources and is covered by their terms, above.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.run_backtest
```

## Layout

```
src/
  data.py         # ERCOT pull via gridstatus + synthetic fallback
  features.py     # calendar / lag / net-load features
  baselines.py    # seasonal-naive forecasters
  gbm.py          # ridge + HistGradientBoosting over engineered features
  windowing.py    # sequence windows + train-only scaling (shared by both DL models)
  torch_lstm.py   # PyTorch seq2seq LSTM
  tf_tcn.py       # TensorFlow dilated causal temporal CNN
  refit.py        # periodic-refit wrapper for expensive models
  backtest.py     # walk-forward harness + Forecaster protocol
  metrics.py      # MAE/RMSE, spike precision/recall, dispatch revenue
scripts/
  pull_data.py    # CLI: fetch + cache real ERCOT data
  run_backtest.py # CLI: baselines only
  run_models.py   # CLI: all six models, one comparison table
  plot_results.py # CLI: figures from a saved run
  refresh_data.py      # CLI: build the live job's data file from current sources
  forecast_next_day.py # CLI: fit on recent history, predict the next 24h (live job)
  score_forecasts.py   # CLI: score past live forecasts once their prices publish
  dashboard.py         # Plotly Dash app: Backtest tab and app wiring
  dashboard_live.py    # the Live Forecast tab
  dashboard_style.py   # light and dark palettes (DASHBOARD_THEME)
tests/
  test_no_leakage.py  # 14 tests asserting only whitelisted data reaches a forecast
  test_losses.py      # 4 tests locking in weighted_mse_loss's spike-weighting behaviour
  test_data.py        # 9 tests: load_weather DST/timezone handling, ERCOT's
                      # HourEnding/DSTFlag conversion, and lag_columns
  test_metrics.py     # 2 tests for score_day (per-day error and battery revenue)
  test_dashboard_live.py  # 2 tests for the Live Forecast tab's track record
```

## How leakage is prevented

This is the part that makes the numbers mean anything, so it is tested rather than
asserted (`tests/test_no_leakage.py`, 14 tests):

- **The harness** refits at every origin on a window that ends strictly before the
  predicted block; folds never overlap.
- **Past features** use lags >= the horizon, so every feature for the next 24h is
  known at the origin. Exogenous series (load, renewables) are excluded from the DL
  input channels *by default*, and every past channel — price and any requested exog —
  is built only from the lookback window ending strictly at the origin. When an exog
  series is requested (`--exog load temp_c`) it is that series' own *past,
  already-realized* values, never a peek at the forecast day. Tested by asserting the
  DL input channels contain price + calendar only when no exog is requested, and
  contain exactly the requested columns, in order, when it is.
- **Known-ahead features are the one deliberate exception**, and it is a whitelist
  rather than a relaxation. `--future-exog temp_c_fc` lets a model see named columns
  of the horizon rows, because some values genuinely are published before the origin:
  calendar encodings are arithmetic on the date, and `temp_c_fc` is the weather
  forecast as it stood ~24h earlier, from Open-Meteo's previous-runs archive. Tomorrow's
  *observed* temperature and *actual* load remain excluded, because neither exists at a
  real bidding deadline. The harness slices the whitelist before handing anything over,
  so a model cannot reach what it was not given, and `walk_forward` refuses outright to
  whitelist the target column. Tested by a spy forecaster asserting that only
  whitelisted columns cross, that they carry hours strictly after the training window,
  and that the assertions ran rather than looping over an empty list.
- **ERCOT's published load forecast is still not ingested.** Its historical vintages
  roll off after about a week, so there is nothing to train on; the weather forecast was
  viable precisely because Open-Meteo archives its past model runs (see Open Questions
  in the logbook).
- **Scaling** statistics are fit on the training block alone. A test injects a 10,000
  $/MWh spike into the validation tail and asserts the scaler's mean and std do not move.
- **Validation splits** are chronological, never random.
- **Periodic refit** (`src/refit.py`) reuses a neural model across several origins to
  keep CPU cost sane. It is deliberately *conservative*: the weights have seen less
  information than a per-origin refit would give, never more.
