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

Full-year walk-forward run: **275 folds**, 90-day rolling training window, 24-hour
horizon, synthetic ERCOT-like prices. Every model sees identical folds.

| Model | MAE | RMSE | Spike recall | Capture ratio | Skill vs naive | Fit time |
|---|---|---|---|---|---|---|
| seasonal-naive 24h | 24.18 | 71.62 | 0.17 | 0.559 | −8.3% | 0.1s |
| seasonal-naive 168h | 22.33 | 67.76 | 0.23 | 0.548 | — | 0.1s |
| ridge | 19.13 | 50.37 | **0.95** | **0.740** | +14.3% | **2s** |
| gradient boosting | 22.12 | 53.51 | 0.65 | 0.575 | +0.9% | 3416s |
| **PyTorch LSTM** | **18.56** | **50.08** | 0.83 | 0.722 | **+16.9%** | 2783s |
| TF temporal CNN | 19.50 | 50.81 | 0.82 | 0.678 | +12.7% | 1763s |

*Skill vs naive = MAE improvement over the better seasonal-naive baseline. Capture
ratio = battery dispatch revenue realised from the forecast, as a fraction of a
perfect-foresight oracle.*

### What actually happened

**The LSTM wins on MAE, and it does not matter.** Ridge is 3% worse on MAE but *better*
on the two things a battery operator is paid for — capture ratio 0.740 vs 0.722 and
spike recall 0.95 vs 0.83 — and it trains in 2 seconds against 46 minutes. If this were
a production decision I would ship ridge and keep the LSTM as a research branch.

**Gradient boosting is the negative result.** 57 minutes of compute for +0.9% skill over
seasonal-naive, worse than ridge on every column. The project README predicted the
opposite (tree ensembles usually beat LSTMs on tabular-ish price data); on this dataset
it lost to a linear model. Reported as-is.

**Caveat that limits all of the above:** this is synthetic data. The generator builds
prices as a largely linear function of net load plus gamma-distributed spikes, which is
close to linearly separable — that plausibly explains why ridge does so well and why the
extra capacity buys so little. **This ranking should not be assumed to hold on real
ERCOT prices.** Phase 4 pulls real data; until then the honest claim is "built and
benchmarked a forecasting stack", not "forecast ERCOT prices".

**Not-quite-identical treatment:** the classical models refit at every origin; the two
neural models refit every 14 origins (see `src/refit.py`). That is conservative for the
DL side — fewer refits means staler weights — but it is not an identical protocol, and
the DL numbers would likely improve slightly under per-origin refitting.

### Where the error lives (`scripts/analyze_misses.py`)

Averages hide everything that matters in this market. For the LSTM:

- **21% of all absolute error comes from the worst 1% of hours**; 44% from the worst 5%.
  Forecast quality is a story about a handful of scarcity hours, not about the mean.
- **Spike recall 0.83 at precision 0.21** — the model cries wolf about 4x for every real
  spike it catches. For a battery that asymmetry may be acceptable (a false positive
  costs a suboptimal charge; a false negative misses the day's revenue), which is exactly
  the F-β reasoning this project uses elsewhere.
- **When it misses a spike, it is usually close: 82% of missed spikes had a spike
  predicted within ±3 hours**, only 18% were blind misses. A model that is an hour late
  is far more useful than one that never saw it coming, and MAE cannot tell them apart.
- **55% of total error sits in hours 05:00–10:00**, the morning ramp. Hours 7–9 alone
  carry 37%.
- **Peaks are systematically under-predicted.** On the worst day the actual peak hit
  $1,320/MWh against a forecast of $180. That is the expected behaviour of an
  MSE-trained model on a heavy right tail — the loss function pays it to regress to the
  mean — and it is the single clearest thing to fix next (quantile loss, or training on
  a spike-weighted objective).

![error by model](results/error_by_model.png)
![error by hour](results/error_by_hour.png)
![forecast examples](results/forecast_examples.png)

## Status

- [x] Phase 0 — project scaffold
- [x] Phase 1 — data pipeline + baselines + walk-forward backtest + metrics
- [x] Phase 2 — scikit-learn gradient boosting + ridge + feature engineering
- [x] Phase 3 — PyTorch LSTM + TensorFlow dilated temporal CNN
- [ ] Phase 4 — real ERCOT data pull + forecast-miss writeup
- [ ] Phase 5 — Plotly Dash dashboard

All six forecasters run under one harness and are compared on identical folds:

```bash
python -m scripts.run_models --quick      # fast smoke run
python -m scripts.run_models              # full year, all models
python -m scripts.plot_results            # figures from the saved run
python -m pytest tests/ -q                # leakage + contract tests
```

The backtest harness runs **out of the box on synthetic data** (no network needed):

```bash
python -m scripts.run_backtest          # synthetic data, baselines
```

Swap in real ERCOT data once `gridstatus` access is verified (see `src/data.py`).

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
tests/
  test_no_leakage.py  # 12 tests asserting no future data reaches a forecast
```

## How leakage is prevented

This is the part that makes the numbers mean anything, so it is tested rather than
asserted (`tests/test_no_leakage.py`, 12 tests):

- **The harness** refits at every origin on a window that ends strictly before the
  predicted block; folds never overlap.
- **Features** use lags >= the horizon, so every feature for the next 24h is known at
  the origin. Exogenous series (load, renewables) are *excluded* — at a real day-ahead
  origin only ERCOT's published *forecasts* of them are available, and using realised
  values would leak. Tested by asserting the DL input channels contain price +
  calendar only.
- **Scaling** statistics are fit on the training block alone. A test injects a 10,000
  $/MWh spike into the validation tail and asserts the scaler's mean and std do not move.
- **Validation splits** are chronological, never random.
- **Periodic refit** (`src/refit.py`) reuses a neural model across several origins to
  keep CPU cost sane. It is deliberately *conservative*: the weights have seen less
  information than a per-origin refit would give, never more.
