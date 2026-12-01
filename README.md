# ERCOT Price Forecasting + Battery Dispatch Backtest

Forecast ERCOT's hourly day-ahead electricity price at the Houston hub, and quantify how forecast
quality drives battery storage revenue. This is a portfolio project that I chose to develop my time
series-forecasting skills: feature engineering for hub prices, training/evaluating forecasting
models, walk-forward backtesting, forecast-miss diagnosis, and a battery-dispatch economic backtest.

## Why ERCOT

Texas has one of the largest grid battery fleets in the US, and ERCOT publishes free high-frequency nodal/hub
prices, load, and generation data. Battery revenue is made by charging in cheap hours and
discharging in expensive ones, meaning that a better price forecast directly translates to more
revenue, which this project measures explicitly.

## Approach

Target: **next-day 24-hour hourly price curve** for one hub (e.g. `HB_HOUSTON`). This is exactly
what battery day-ahead bidding consumes.

Models, baseline → machine learning (ML) → deep learning (DL) (each compared under the same
backtest):

| Stage    | Framework            | Model                                            |
| -------- | -------------------- | ------------------------------------------------ |
| Baseline | numpy/pandas         | Seasonal-naive (same hour yesterday / last week) |
| ML       | **scikit-learn**     | Gradient boosting on engineered features         |
| DL       | **PyTorch**          | LSTM, multi-horizon                              |
| DL       | **TensorFlow/Keras** | 1-D temporal CNN (architecture comparison)       |

### Key predictive features

- Calendar: hour, day of week, month
- Price lags: 24h, 48h and 168h, plus rolling statistics
- System load and Houston temperature (optional inputs to the neural models)
- ERCOT's own forecasts of load, wind and solar for the day being predicted, as published before
  the 10:00 Central bid deadline the day before (second results table below)

### Evaluation

- **Walk-forward / rolling-origin backtest** (no leakage)
- Metrics: MAE, RMSE, **price-spike precision/recall** (prices can go negative — avoid MAPE)
- **Battery-dispatch backtest**: greedy charge/discharge off the forecast, measure realized revenue
  vs. a perfect-foresight oracle (the "capture ratio")
- **Forecast-miss diagnosis**: largest errors cluster on scarcity/ramp events

## Results

Real ERCOT data (`data/ercot_2024_2025.parquet`, 2024-01-01 to 2025-12-31, hourly): **640 folds**, 90-day
rolling training window, 24-hour horizon. Every model sees identical folds. Full experiment history
and per-model diagnosis can be found in `logbook/README.md`, and this table gives the main results
(`results/model_comparison.csv`).

| Model                  | MAE       | RMSE      | Spike recall | Capture ratio | Skill vs naive | Fit time |
| ---------------------- | --------- | --------- | ------------ | ------------- | -------------- | -------- |
| **seasonal-naive 24h** | **11.55** | 49.88     | 0.458        | **0.803**     | 0% (reference) | 0.1s     |
| seasonal-naive 168h    | 14.51     | 53.38     | 0.296        | 0.793         | −25.7%         | 0.1s     |
| ridge                  | 13.15     | 41.17     | 0.358        | 0.839         | −13.9%         | 4s       |
| gradient boosting      | 12.79     | 43.00     | 0.469        | 0.732         | −10.7%         | 598s     |
| PyTorch LSTM           | 12.59     | **39.45** | 0.246        | 0.718         | −9.0%          | 1823s    |
| TF temporal CNN        | 13.97     | 41.85     | 0.126        | 0.345         | −21.0%         | 3081s    |

_"Skill vs naive" is the MAE improvement over the better seasonal-naive baseline. "Capture ratio" is
the battery dispatch revenue realised from the forecast, as a fraction of a perfect-foresight
oracle._

_Reproducibility caveat: re-running this backtest reproduces five of these six rows bit-for-bit. The
TF temporal CNN row does not: it was produced before `src/tf_tcn.py` enabled op-level determinism,
so it is one draw rather than a fixed property of the architecture (2026-09-15 logbook entry). The
code is now deterministic across runs, but this row has not been regenerated since._

### What actually happened

**On past prices alone, every built model loses to doing nothing.** "Same hour yesterday" is not a
strawman baseline here — it beats ridge, gradient boosting, and both neural nets on MAE, and it
beats everything except ridge on capture ratio. The LSTM comes closest (9% worse on MAE) and does
win on RMSE, meaning it avoids the single largest misses better than naive does, but that doesn't
translate into more realized battery revenue.

**Given ERCOT's own load, wind and solar forecasts, ridge earns the most.** The same 640 days, with
the three forecasts added as inputs (`data/ercot_2024_2025_fc_ercot.parquet`):

| Model                           | MAE   | RMSE  | Spike recall | Capture ratio | Fit time |
| ------------------------------- | ----- | ----- | ------------ | ------------- | -------- |
| seasonal-naive 24h (unchanged)  | 11.55 | 49.88 | 0.458        | 0.803         | 0.1s     |
| ridge + ERCOT forecasts         | 12.35 | 38.46 | 0.600        | **0.929**     | 5s       |
| gradient boosting + ERCOT       | 11.47 | 46.14 | **0.665**    | 0.849         | 673s     |
| PyTorch LSTM + ERCOT (2 seeds)  | 12.94 | 38.61 | 0.553        | 0.842         | 2,093s / 18,616s* |

\* Fit time for each seed: seed 1 took 2,093s and seed 0 took 18,616s. The cause of the gap
wasn't recorded.

Ridge's capture ratio of 0.929 beats every other model by more than chance: a paired bootstrap
over the 640 test days (`scripts/bootstrap_compare.py`), redrawing them in 14-day blocks so that
spells of similar weather stay together, puts the gap at least +0.052 in every comparison. Every model's capture ratio improves with the forecasts, so the gain comes from the inputs rather than
from model complexity. Naive still isn't beaten on MAE: gradient boosting's 11.47 against 11.55 is
well within chance (95% range −1.97 to +2.21). The LSTM row is the mean of two seeds, which differ
by 0.3 on MAE. Details are in the 2026-11-13 and 2026-11-16 logbook entries.

**This is a live, ongoing investigation, not a shipped result.** Two follow-up experiments on the
LSTM are logged in detail in `logbook/README.md`: feeding it past system load as an extra input and
a spike-weighted training loss. More recent experiments, on a longer training window and on
known-ahead inputs, are there too.

**Not-quite-identical treatment:** the classical models refit at every origin, whereas the two
neural models refit every 14 origins (see `src/refit.py`). That is conservative for the DL side, as
fewer refits means staler weights. However, it is not an identical protocol, and the DL numbers
would likely improve slightly under per-origin refitting.

### Where the error lives (`scripts/analyze_misses.py`, real data)

Averages hide everything that matters in this market. For the LSTM:

- **18% of all absolute error comes from the worst 1% of hours**; 34% from the worst 5%. Forecast
  quality is a story about a handful of scarcity hours, not about the mean.
- **Spike recall 0.246 at precision 0.353** — on real data the model misses most real spikes; it is
  conservative, not trigger-happy.
- **When it misses a spike, it is usually blind, not late: 82% of missed spikes had no spike
  predicted within ±3 hours**, only 18% were near misses. MSE training gives the model no reason to
  react early to a spike it has never been shown a comparable precedent for.
- **48% of total error sits in the six evening-peak hours, 16:00–21:00** (a quarter of the day) —
  hour 19 alone carries 13%. This is consistent with the duck-curve pattern (solar output falling
  while demand is still high), though it hasn't been checked against the solar forecasts that are
  now an input.
- **Peaks are systematically under-predicted.** On the worst day (2024-05-08) the actual peak hit
  $2,215.08/MWh against a forecast of $70.97 — an underprediction of over $2,100. That is the
  expected behaviour of an MSE-trained model on a heavy right tail (the loss function pays it to
  regress to the mean), and a spike-weighted loss has since been tried and found not to fix it (see
  logbook).

![error by model](results/error_by_model.png) ![error by hour](results/error_by_hour.png)
![forecast examples](results/forecast_examples.png)

## Status

- [x] Phase 0 — project scaffold
- [x] Phase 1 — data pipeline + baselines + walk-forward backtest + metrics
- [x] Phase 2 — scikit-learn gradient boosting + ridge + feature engineering
- [x] Phase 3 — PyTorch LSTM + TensorFlow dilated temporal CNN
- [x] Phase 4 — real ERCOT data pull + forecast-miss writeup
- [x] Phase 5 — Plotly Dash dashboard and live forecast (daily forecast job running since
      2026-10-07; dashboard deployed on Render at https://ercot-price-forecast.onrender.com)

### Live forecast

A GitHub Actions job (`.github/workflows/daily_forecast.yml`) runs once a day. It refreshes prices, load
and temperature from current sources, retrains seasonal-naive, ridge, gradient boosting and the LSTM
on the last 90 days, forecasts tomorrow's 24 hourly prices, and scores earlier forecasts once their
real prices have published. Results go to the `live-data` branch, which the dashboard's Live
Forecast tab reads. Since 2026-11-17 it also fetches ERCOT's load, wind and solar forecasts and
runs ridge and gradient boosting with them, so the backtest result above can be checked on days
no model has seen.

The job is scheduled for 12:00 UTC, hours before ERCOT's day-ahead market for the next day closes
at 10:00 Central, but GitHub starts scheduled jobs when it has capacity: from October to early
November 2026 this one started 2.5 to 9 hours late. So most forecasts are made after the market
closes, and some after ERCOT posts the predicted day's prices (around 12:32 Central). A trader could
not have bid with those, but none of them is leaky: the job only reads data through the end of
the day it runs on, so the prices it predicts never enter it. The Live Forecast tab says, for
each forecast, whether it was made before or after the close.

All six forecasters run under one harness and are compared on identical folds:

```bash
python -m scripts.run_models --quick      # fast smoke run, synthetic data
python -m scripts.run_models --real --data data/ercot_2024_2025.parquet  # full backtest, real ERCOT data
python -m scripts.plot_results            # figures from the saved run
python -m pytest tests/ -q                # leakage, loss-function, and data tests
```

The backtest harness also runs **out of the box on synthetic data** (no network needed), which is
what the quick smoke test uses:

```bash
python -m scripts.run_backtest          # synthetic data, baselines
```

The backtest dataset is pulled from ERCOT's archives via `gridstatus` and cached locally
(`python -m scripts.pull_data`). The live job reads ERCOT's Public Data API instead
(`python -m scripts.refresh_data`, which needs free API credentials). Temperature comes from
Open-Meteo in both cases.

## Data sources

- **Prices and load:** ERCOT (Electric Reliability Council of Texas) public market data, fetched
  through [`gridstatus`](https://github.com/gridstatus/gridstatus) and ERCOT's Public Data API.
  ERCOT does not guarantee the accuracy of analyses built on its data, and nothing here is endorsed
  by ERCOT.
- **Temperature:** [Weather data by Open-Meteo.com](https://open-meteo.com/), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The values are used as published for
  one Houston grid point; where the day-ahead forecast archive has gaps, they are filled with
  observed temperature (see the logbook).

## How this was built

This project was built in collaboration with Claude, Anthropic's AI coding assistant, used as a pair
programmer and tutor. The questions asked, the experiments chosen and the conclusions drawn are
mine. The assistant wrote much of the scaffolding; I wrote and tested selected functions myself as a
way of learning the methods, and reviewed the rest. Commits made this way carry a `Co-Authored-By`
line.

## Licence

Code is released under the MIT licence (see `LICENSE`). The data belongs to its sources and is
covered by their terms, above.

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
  fetch_ercot_forecasts.py # CLI: ERCOT's load/wind/solar forecast postings from the API archive
  add_ercot_forecasts.py   # CLI: join them (and net load) onto the backtest data file
  run_backtest.py # CLI: baselines only
  run_models.py   # CLI: all six models, one comparison table
  plot_results.py # CLI: figures from a saved run
  bootstrap_compare.py     # CLI: paired block bootstrap between two saved runs
  analyze_misses.py        # CLI: where and when a model's largest errors happen
  ridge_forecast_weights.py # CLI: ridge's weights on ERCOT's forecasts at every origin
  plot_*.py, spike_weight_quick_test.py # one-off figures and checks for logbook entries
  refresh_data.py      # CLI: build the live job's data file from current sources
  live_fetch.py        # downloads the live-data branch for the deployed dashboard
  forecast_next_day.py # CLI: fit on recent history, predict the next 24h (live job)
  score_forecasts.py   # CLI: score past live forecasts once their prices publish
  dashboard.py         # Plotly Dash app: Backtest tab and app wiring
  dashboard_live.py    # the Live Forecast tab
  dashboard_style.py   # light and dark palettes (DASHBOARD_THEME)
  wsgi.py              # entry point the Render deployment serves
tests/
  test_no_leakage.py  # 15 tests asserting no future data reaches a forecast
  test_losses.py      # 4 tests locking in weighted_mse_loss's spike-weighting behaviour
  test_data.py        # 19 tests: load_weather DST/timezone handling, ERCOT's
                      # HourEnding/DSTFlag conversion, lag_columns, and the
                      # ERCOT API and weather retries
  test_metrics.py     # 2 tests for score_day (per-day error and battery revenue)
  test_dashboard_live.py  # 2 tests for the Live Forecast tab's track record
  test_refit.py       # 1 test: a reused model builds its calendar for the day being forecast
  test_future_calendar.py  # 3 tests for the compact horizon calendar
```

## How leakage is prevented

This is the part that makes the numbers mean anything, so it is tested rather than asserted
(`tests/test_no_leakage.py`, 15 tests):

- **The harness** refits at every origin on a window that ends strictly before the predicted block;
  folds never overlap.
- **Features** use lags >= the horizon, so every feature for the next 24h is known at the origin.
  Exogenous series (load, renewables) are excluded from the DL input channels _by default_, and
  every channel — price and any requested exog — is built only from the lookback window ending
  strictly at the origin, never from the horizon being predicted. When an exog series is requested
  (`--exog load temp_c`) it is that series' own past, already-realized values, never a peek at the
  forecast day. One caveat: the backtest lets those inputs run up to the last hour before the
  forecast day, which is later than a trader bidding at 10:00 would have them. The live job lags
  them by 24 hours for that reason, and the size of the effect on the backtest is unmeasured (see
  `logbook/OPEN.md`). ERCOT's own forecasts for the forecast day come in separately, as
  known-ahead inputs (next point). Tested by
  asserting the DL input channels contain price + calendar only when no exog is requested, and
  contain exactly the requested columns, in order, when it is.
- **Known-ahead features are the one deliberate exception**, and it is a whitelist rather than a
  relaxation. `--future-exog temp_c_fc` lets a model see named columns of the horizon rows, because
  some values genuinely are published before the origin: calendar encodings are arithmetic on the
  date, and `temp_c_fc` is the weather forecast as it stood about 24 hours earlier, from
  Open-Meteo's previous-runs archive. `load_fc`, `wind_fc` and `solar_fc` are ERCOT's own
  load, wind and solar forecasts, each from the last posting before 10:00 Central the day before,
  the bid deadline. Tomorrow's _observed_ temperature and _actual_ load remain
  excluded, because neither exists at a real bidding deadline. The harness slices the whitelist
  before handing anything over, so a model cannot reach what it was not given, and `walk_forward`
  refuses outright to whitelist the target column. Tested by a spy forecaster asserting that only
  whitelisted columns cross, that they carry hours strictly after the training window, and that the
  assertions ran rather than looping over an empty list.
- **Scaling** statistics are fit on the training block alone. A test injects a 10,000 $/MWh spike
  into the validation tail and asserts the scaler's mean and std do not move.
- **Validation splits** are chronological, never random.
- **Periodic refit** (`src/refit.py`) reuses a neural model across several origins to keep CPU cost
  sane. It is deliberately _conservative_: the weights have seen less information than a per-origin
  refit would give, never more.
