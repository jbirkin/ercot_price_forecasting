# Logbook

Working documentation for the ERCOT price-forecasting project: what was built, what
was measured, and why each design decision was taken.

This is deliberately separate from docstrings. Docstrings say what a function does;
these notes say why it is that shape, what was tried, and what is still untested.

## Conventions

- One document per topic, named `NN-topic.md` so the reading order is obvious.
- Every number in here must be reproducible from the repo. If a figure is quoted,
  name the script or command that produced it.
- Record what is *not* known as carefully as what is. An untested assumption written
  down is worth more than a confident sentence that turns out to be wrong.
- Date any claim that could drift (results, library behaviour, data availability).

## Index

| Doc | Covers |
|---|---|
| [01-decision-trees.md](01-decision-trees.md) | How a single tree is fitted, worked through on real ERCOT data |

## Open questions

- **The backtest may give exogenous inputs a later cutoff than a trader would have.**
  `walk_forward` forecasts day D+1 from history through the last hour of day D, for
  every column. Under ERCOT's Nodal Protocols (Section 4, checked 2026-10-07 via NPRR
  903 and related revision documents on ercot.com), day-ahead submissions for D+1 close
  at 10:00 on day D, when clearing starts, and results including settlement point
  prices are posted as soon as practicable and no later than 13:30. Day D's *prices* are known by then, having cleared on D-1. Day D's actual load
  and temperature after about 10:00 are not. Runs using `--exog load temp_c` therefore
  see roughly 14 hours of exogenous history that would not exist at bid time;
  price-only runs are unaffected. Size of the effect is unmeasured. It also decides how
  the live data file should treat its ragged end (2026-10-06 entry below).
- **Historical load-forecast vintages** are unavailable through gridstatus (retention
  is 5-7 days). ERCOT's Public Data API is now registered and reachable (2026-10-05
  entry below) and may serve them; untested. Its actual-load endpoint does work.
- **Whether to rebuild the dataset on the Public API's actual load** rather than the
  settled report, so training and live inference share one source. Measured gap is
  0.56%; closing it costs a full re-baseline.
- **Deep models may be under-trained** rather than unsuited. `refit_every=14` over a
  90-day window is a small budget; the gap to the naive baseline is a floor, not a
  ceiling.
- **Spike-weighted MSE at alpha=0.05 is a clear net loss** (2026-08-31 entry below).
  Untested alternatives: a much smaller alpha (the two-fold quick test at 0.01 showed
  no visible effect either way, so the damage may set in somewhere between 0.01 and
  0.05); asymmetric loss (only penalize under-prediction on spikes, leave calm-day
  behavior untouched); quantile loss targeting a high percentile instead of reweighting
  the mean.
- **Why `train_days=180` still underperforms `train_days=90` even excluding its
  cold-start block** (2026-09-01 entry below). Two untested, undistinguished causes:
  `epochs=60` may be insufficient for a training set twice the size (under-convergence,
  not more information), or the extra months dilute recent signal with
  less-representative older grid conditions. Would need an epoch sweep at
  `train_days=180` (does more training time close the gap?) to tell them apart.
- **The published `tf_tcn` row predates the determinism fix** (2026-09-15 entry below).
  `src/tf_tcn.py` now calls `tf.keras.utils.set_random_seed` and
  `enable_op_determinism()`, and predictions agree to 8 decimal places across separate
  process invocations (commit 0d98fed). That pins future runs without recovering any
  past number: the README row is still one draw from the nondeterministic code and has
  not been regenerated. How wide the run-to-run spread was is unknown.
- **`results/` is a shared mutable output directory** — `--out` defaults to it, so any run
  overwrites the previous run's predictions, and they are gitignored so nothing is
  recoverable. This has now caused one real data-consistency incident. The
  `results/experiments/<name>/` convention exists but the default path does not follow it.
- **`load + temp_c` beats the README's headline no-exog torch_lstm result on
  MAE/RMSE/capture** (2026-09-09 entry below). Not yet decided whether to promote it
  to the headline table — it costs 75% more fit time for the gain, and the headline
  currently exists specifically to show "every model loses to naive," which this
  result doesn't change (naive is still better on MAE).

## 2026-11-12 — ERCOT's own load, wind and solar forecasts: what the archive holds

**What this is.** Groundwork for using ERCOT's published forecasts as model inputs
(branch `ercot-forecast-fetcher`, `scripts/fetch_ercot_forecasts.py`). Three reports, all
posted hourly through the Public Data API and kept in its archive back past 2023:
`np3-565-cd` (seven-day load forecast by model), `np4-732-cd` (wind) and `np4-737-cd`
(solar). We keep one column from each: the in-use load forecast's `SystemTotal`,
`STWPF_SYSTEM_WIDE` (wind) and `STPPF_SYSTEM_WIDE` (solar), ERCOT's central estimates.

**As-of rule.** For forecast day D, use the last posting made before 10:00 Central on
D-1, the day-ahead bid deadline (`src.data.last_posting_before_deadline`, tested in
`tests/test_no_leakage.py`). Checked against the archive's posting list for all 731
days of 2024-2025: load always posts at 09:30, wind and solar at 09:55 (4-6 minutes
before the deadline), and no posting was late or missing on any day. Solar is missing 3
of about 18,300 postings over the period, none of them at 09:xx.

**Findings.**

- **The in-use load model is not always `X`.** Each posting carries eight load forecasts
  (A3, A6, E, E1, E2, E3, M, X) and an `InUseFlag`. In the 2026-11-09 09:30 posting `X`
  was flagged for every day, but in the 2024-11-02 09:30 posting the flag was on E (2-3
  Nov), E3 (4 Nov) and M (5-9 Nov), never `X`, and `X` ran about 10% above E (45,700 vs
  41,600 MW, 3 Nov HE 8). We therefore take the flagged row hour by hour. ERCOT's
  presentations describe E-E3 (one in-house neural-network/regression model fed four
  different weather forecasts), A3/A6 (older models that over-forecast very hot and
  cold days) and M (a weighted average of the other six), sources: ERCOT WMWG
  2021-09-22 "MTLF Performance", ERCOT Board 2024-06-11 "Load Forecasting". None defines
  `X`; the 2019 overview says "Operators determine the active forecast".
- **Solar labels the spring-forward day differently.** On the day clocks go forward,
  wind and load skip hour-ending 3; solar skips hour-ending 2 and keeps 3. Seen in every
  posting checked (four around 2024-03-10, one for 2025-03-09). Reading solar's 3 as
  the hour 01:00-02:00 (labelled by the clock time at which it ended) is our
  interpretation, not documented; solar is zero at that hour, so the values cannot
  confirm it. `forecast_day_from_posting` relabels it, with a test.
- **Archive files differ from the API's JSON.** Dates are `MM/DD/YYYY`, flags are `Y`/`N`,
  load hours are `"1:00"` (not zero-padded) and wind/solar hours are integers. Solar's
  actual-output column was renamed from `ACTUAL_SYSTEM_WIDE` (2024) to `SYSTEM_WIDE_GEN`
  (2025); the forecast column names did not change.
- **The archive listing uses a private gridstatus method**
  (`ErcotAPI._get_historical_data_links`, gridstatus 0.36.0), the only way
  it exposes. It may change without notice between versions.

**Not yet known.** Whether these inputs improve any model under the walk-forward
backtest (next step), and how often the in-use load model changes across 2024-2025.

## 2026-10-21 — first 13 days of live forecasts: a calm fortnight, close results

**What this is.** The daily GitHub Actions job (`.github/workflows/daily_forecast.yml`)
has run every day since 2026-10-07, retraining seasonal-naive, ridge, gradient boosting
and the LSTM on the last 90 days and forecasting the next day's Houston hub day-ahead
prices. Each forecast is scored once that day's prices publish (`src.metrics.score_day`).
These are the first 13 scored days, 2026-10-08 to 2026-10-20, from `scores.csv` on the
`live-data` branch. Battery revenue is per MW of a 4-hour battery, one cycle a day at 90%
efficiency; perfect foresight would have earned $1,940 over the period.

| model | revenue | captured | mean daily MAE | days best on revenue | days best on MAE |
|---|---|---|---|---|---|
| gradient boosting | $1,690 | 87.1% | 10.5 | 6 | 3 |
| ridge | $1,653 | 85.2% | 10.0 | 6 | 4 |
| seasonal-naive | $1,617 | 83.4% | 11.6 | 5 | 3 |
| LSTM | $1,538 | 79.3% | 13.0 | 1 | 3 |

Ties count for each model involved, so the last two columns sum to more than 13.
Captured is total revenue over total perfect-foresight revenue.

| model | captured, backtest (640 days) | captured, live (13 days) |
|---|---|---|
| seasonal-naive | 80.3% | 83.4% |
| ridge | 83.9% | 85.2% |
| gradient boosting | 73.2% | 87.1% |
| LSTM | 71.8% | 79.3% |

**Caveats, which outweigh the ranking.**

- **Thirteen days.** Gradient boosting's lead over seasonal-naive is $72 over the period,
  about $5.50 a day, and the order changes from day to day; each of the top three was
  best on 5 or 6 days. The backtest's seed-spread finding (2026-10-06 entry on the
  `future-covariates` branch) is a reminder of how much single numbers move.
- **No spikes.** The highest price on any day was $153, and most days peaked between $45
  and $85. The backtest's largest errors, and seasonal-naive's advantage, came from
  spike days, and none has occurred live. The live record says nothing yet about spikes.
- **The dispatch rule always cycles.** On 2026-10-16 prices barely moved (daily maximum
  $37, perfect foresight $39) and every model lost money: gradient boosting -$20, LSTM
  -$5, ridge -$26, seasonal-naive -$33. A real operator would leave the battery idle on
  such a day. The same rule is used in the backtest, so the comparison is consistent,
  but calm days look slightly worse than they would in practice.
- **Run timing.** The 12:00 UTC schedule started between 09:32 and 15:30 Central.
  Three forecasts were made before the 10:00 day-ahead close. Two (for 2026-10-13 and
  2026-10-14) were made after that day's prices had published at about 13:30. No
  information leaked, because the refresh stops at the end of the current day, but on
  those two days the forecast did not precede the prices it predicts.
- **The simulation is generous.** It assumes the battery's own trades do not move
  prices, ignores wear per cycle, assumes every intended trade happens at the day's
  price where a real market accepts or rejects offers, and leaves out ancillary-service
  revenue, which has been a large share of battery income in ERCOT. Capture ratios are
  useful for comparing forecasts with each other, not as an estimate of what a battery
  would earn.

**Reading it.** On ordinary days the daily price shape is regular enough that any of the
simple models captures most of the available revenue, and that revenue is small: the
backtest's perfect-foresight figure is about $171 a day per MW. Where a better forecast
would matter is the rare spike day, which this period did not contain.

## 2026-10-06 — day-ahead prices from the Public Data API match the archive exactly

**Why this ran.** `load_ercot_prices` reads gridstatus's yearly DAM archive, which lags
about six days. The weekly forecast job needs prices up to the forecast origin, so the
question was whether the Public Data API serves the same series or merely a similar one
(as turned out to be the case for load, 2026-10-05 entry below).

**What was added.** Two fetchers in `src/data.py`: `load_ercot_recent_prices`
(`/np4-190-cd/dam_stlmnt_pnt_prices`, filtered by `settlementPoint`) and
`load_ercot_actual_load` (`/np6-345-cd/act_sys_load_by_wzn`). Both endpoints label rows
by day, `HourEnding` and `DSTFlag`, so one helper, `_hour_ending_to_interval_start`,
converts either to tz-aware interval starts.

**Result: it is the same series.** API rows for `HB_HOUSTON`, converted with that
helper and inner-joined to the cached archive prices in `data/ercot.parquet`:

| delivery days | API rows | matched | max abs difference |
|---|---|---|---|
| 2025-11-01..03 (fall-back) | 73 | 73 | 0.0 |
| 2025-03-08..10 (spring-forward) | 71 | 71 | 0.0 |
| 2024-11-02..04 (fall-back) | 73 | 73 | 0.0 |

To reproduce: `load_ercot_recent_prices(a, b)` joined to
`pd.read_parquet("data/ercot.parquet")["price"]` on the index, for each range above.
So unlike load, switching the live job to the API introduces no source caveat for price.

**This also settles which fall-back row is which.** The unflagged `02:00` row is the
first pass through 01:00 (CDT, UTC-5); the row with `DSTFlag=True` is the repeat (CST,
UTC-6). On 2025-11-02 the two prices are 45.35 and 46.86, and they match the archive
only in that order. The load data could not show this, because the two load sources
differ by hundreds of MW in every hour. Note the meaning is inverted relative to pandas:
`tz_localize(ambiguous=...)` takes True to mean daylight time, so the helper passes
`~dst_flag`.

**The API does not return rows in time order.** On 2025-11-02 the flagged row came back
ahead of the unflagged one. Both fetchers sort by the converted index, and
`tests/test_data.py` feeds the price fetcher out-of-order rows to hold that in place.

**Publication timing, as observed at 10:53 Central on 2026-10-06.** Prices were
available through delivery day 2026-10-06 and absent for 2026-10-07. Actual load was
available through 2026-10-05. Open-Meteo's archive temperature was available through
2026-10-06 00:00. The three inputs therefore end at different times on any given
morning; see the first open question above.

**Not yet built:** the script that stitches the three series into the live job's data
file. The workflow's refresh step is still a stub.

## 2026-10-05 — ERCOT's Public Data API closes the load-source question, and measures a 0.56% gap

**Why this came up.** Building the live forecast needs load right up to the forecast
origin. `src/data.py` uses `get_hourly_load_post_settlements`, which lags ~25 days --
useless live. gridstatus's realtime `get_load` is current to the minute but only
reaches back ~14-25 days, and crucially **the two never overlap**: realtime stops
before settled starts. So a live job feeding realtime load to models trained on settled
load would have been a distribution shift that could not be measured at all, only
guessed at.

**What the Public Data API provides.** Registering at apiexplorer.ercot.com (free; a
subscription key is generated by subscribing to the "Public API" product, which is a
separate step from signing up) exposes `/np6-345-cd/act_sys_load_by_wzn`, *Actual
System Load by Weather Zone*: hourly actual load, published next operating day, with
years of history. `np6-346-cd` serves the same by forecast zone. gridstatus has no
wrapper method for either, so they are reached via `api.hit_ercot_api(endpoint,
operatingDayFrom=..., operatingDayTo=...)`.

**The measurement, over 168 hours of 2024-06-01..07:**

| | value |
|---|---|
| mean absolute difference | 307 MW |
| as a share of load | 0.56% |
| max absolute difference | 1,079 MW |
| direction | API consistently **higher** than settled |

The gap is systematic rather than noise, which is what settlement reconciliation
implies: the operational figure is published next-day, the settled one is reconciled
later. The point is that it is now a known 0.56%, not an unmeasurable unknown.

**Two format details that would silently corrupt the series if missed.** `HourEnding`
is 1-indexed and denotes the hour *ending*, so `01:00` is the midnight hour and the
values must be shifted back one hour. And a `DSTFlag` column disambiguates the
fall-back hour explicitly -- better than the archive path, which has to infer it.

**What this does and does not change.** It does not affect the 2026-10-05 architecture
backtest: every arm there draws load from the same frozen snapshot, so the discrepancy
is common to all of them and cancels out of the comparison. It does mean that every
absolute number in the README carries a 0.56% load-source caveat, and that a live
system fed API load would see inputs drawn slightly differently from its training data.

**Untested:** whether rebuilding the whole dataset on `np6-345-cd` and re-establishing
the baseline is worth the compute. That would make training and live inference draw
from one series and remove the discrepancy entirely rather than bounding it -- at the
cost of shifting every published number slightly.

## 2026-09-15 — five of six models reproduce exactly on re-run; `tf_tcn` does not

**Why this ran.** `results/` had accumulated prediction files from three different runs
(the headline 640-fold run, a `--quick --real` 670-fold run, and a synthetic smoke test),
because `--out` defaults to `results/` and every run silently overwrites the last. The
prediction parquets are gitignored, so the headline run's were unrecoverable. Re-ran the
full headline backtest (`python -m scripts.run_models --real`, all defaults, six models,
~2.5h wall clock) to get one internally consistent set before building the dashboard on
top of it.

**Result: the seeds hold for five models, not for the sixth.**

| | committed | re-run | delta |
|---|---|---|---|
| tf_tcn MAE | 14.159 | 13.973 | −0.185 |
| tf_tcn RMSE | 41.311 | 41.851 | +0.540 |
| tf_tcn capture ratio | 0.398 | 0.345 | −0.053 |
| tf_tcn spike recall | 0.094 | 0.126 | +0.033 |
| tf_tcn fit_seconds | 5,986.8 | 3,080.8 | −2,906.0 |

`seasonal_naive_24h`, `seasonal_naive_168h`, `ridge`, `gbm` and `torch_lstm` all came back
bit-for-bit identical on MAE/RMSE/capture; only their `fit_seconds` moved, which is
wall-clock noise. So this is not general flakiness — it is specific to the TensorFlow model.

**Cause.** `src/tf_tcn.py` calls `tf.random.set_seed(seed)` and `np.random.seed(seed)`.
That is enough for PyTorch (`torch.manual_seed` makes `torch_lstm` reproducible), but not
for TensorFlow on CPU, which also needs `tf.config.experimental.enable_op_determinism()`
and usually constrained intra/inter-op threading — multithreaded float reductions
accumulate in nondeterministic order. The halved fit time is the tell: early stopping fired
at a very different epoch, so this is a genuinely different trained model, not rounding
drift.

**What it means for the numbers.** Any single `tf_tcn` figure in this repo is one draw from
a distribution, not a property of the architecture. The README table now carries this
caveat and the 2026-08-25 entry's `(14.16)` is annotated. The other five models' numbers
are reproducible and can be quoted as-is. Note the direction of the change is mixed —
MAE and spike recall improved, RMSE and capture ratio got worse — so this is not a case of
one run simply being "better".

**Untested:** how wide the spread actually is (would need several seeded runs to know), and
whether enabling op determinism shifts `tf_tcn`'s typical performance rather than just
pinning it.

## 2026-09-09 — temp_c (Open-Meteo weather) as an exog channel: modest, real win

**What changed.** Added a new data source (`src/data.py:load_weather`, Open-Meteo's
free historical archive — Houston point, no API key) and ran
`torch_lstm --exog load temp_c` at identical settings to the existing `load_90d`
baseline (`train_days=90 refit_every=14 epochs=60`, real data, same 640 folds), so
this is directly comparable without any date-matching — unlike the train_days=180
comparison below, both runs share the exact same fold structure and test dates.

| | MAE | RMSE | spike recall | spike precision | capture ratio | fit time |
|---|---|---|---|---|---|---|
| load only (`results/experiments/load_90d/`) | 13.029 | 39.881 | 0.293 | 0.332 | 0.728 | 1,875.5s |
| load + temp_c (`results/experiments/load_temp_90d/`) | 12.545 | 39.357 | 0.279 | 0.343 | 0.737 | 3,281.0s |

**Result: a modest, real improvement, not a wash.** MAE down 3.7% (13.029 → 12.545),
RMSE down 1.3%, capture ratio up (0.728 → 0.737). Spike detection is close to a wash —
recall fell slightly (0.293 → 0.279) while precision rose (0.332 → 0.343), so the model
catches marginally fewer real spikes but false-alarms less; spike F1 barely moves
(0.311 → 0.307). This is also better than the current README headline torch_lstm
number (no-exog: MAE 12.587, RMSE 39.451, capture 0.718) on every metric except spike
recall, which the no-exog model doesn't track meaningfully differently either.

**Cost note.** Fit time rose 75% for one extra input channel (1,875.5s → 3,281.0s),
more than the "slightly more compute" expected going in — worth remembering before
adding further exog channels casually.

**Getting temp_c into the pipeline was its own multi-bug story** (DST spring-forward
collision, DST fall-back hour silently dropped, a tz-object identity mismatch that
made a join silently relabel to UTC) — see `tests/test_data.py` and the commit history
for `src/data.py`, not repeated here since none of it affects this result's validity.

## 2026-09-01 — train_days=180 doesn't beat train_days=90 once test dates match

**What changed.** No code — ran `torch_lstm --exog load --train-days 180`
(`--refit-every`, `--epochs`, `--lookback` unchanged) as a follow-up to the 2026-08-30
load experiment, to test whether a training window spanning more than one extreme
price event fixes the single-spike overfit diagnosed there (origin 42's 90-day window
containing only the $2,215.08 spike). Full run: 550 folds, `results/experiments/load_180d/`.

**First read of the raw numbers looked like a big win — MAE 12.590, RMSE 25.427
(vs. the 90-day+load run's MAE 13.03, RMSE 39.88) — but this was a same-model,
different-test-set comparison, not a fair one.** A longer training window pushes the
first forecastable date later: the 180-day run's test set starts 2024-06-29, the
90-day run's starts 2024-03-31. That gap excludes the two largest spikes in the
dataset — $2,215.08 (2024-05-08) and $1,519.63 (2024-05-26) — from the 180-day run's
test set entirely; they become pure training data, never scored against. Since RMSE is
dominated by the largest squared errors, removing the two worst days from the test set
shrinks RMSE by construction, independent of whether the model learned anything.

**Re-scored all three runs (baseline, 90-day+load, 180-day+load) on the shared test
window (2024-06-29 onward) via `src.metrics.summarize` on the date-filtered
predictions** — no new script, done inline:

| | MAE | RMSE | spike recall | capture ratio |
|---|---|---|---|---|
| baseline (90d, no load) | 11.119 | 23.859 | 0.232 | 0.695 |
| 90-day + load | 11.168 | 23.782 | 0.303 | 0.736 |
| 180-day + load | 12.590 | 25.427 | 0.300 | 0.702 |

On matched dates, **180-day+load is worse than 90-day+load on every column**, and
worse than the no-load baseline on MAE/RMSE too. The multi-spike-window hypothesis
does not hold: doubling the training window did not fix the single-spike overfit
problem it was meant to address, and cost accuracy elsewhere.

**A secondary, cleaner finding fell out of doing this fairly.** On the shared window,
90-day+load is a real, not mixed, win over the no-load baseline: +31% spike recall and
+5.9% capture ratio for ~0% MAE/RMSE cost. The original "mixed result" verdict from
the 2026-08-30 entry (full 640-fold, +3.5% MAE) was measuring across a test set that
included the block-42 failure window; on this later slice, where that failure isn't
present, load looks unambiguously good.

**Takeaway, and a general lesson:** a walk-forward backtest's training-window length
doesn't just change how much data a model sees — it changes which dates are even
eligible to become test targets, because the first fold can't start until one full
window has elapsed. Two "full backtests" run at different `train_days` are not
comparable on their own reported aggregate metrics; they have to be re-scored on their
common date range first.

**Why the 180-day window underperforms, part 1: a severe cold start.** The very first
fitted model (trained on 2024-01-01 to 2024-06-29, backing folds 0-13) is
catastrophically miscalibrated — MAE 36.11 for that block vs. 7.85 for the very next
one (folds 14-27, two weeks later). Looking directly at 2024-07-02 (one of the worst
days in that block): the model isn't missing a spike, it's grossly overpredicting an
ordinary day across nearly every hour (predicted $90-150/MWh against an actual range
of $11-50). Block 3 (folds 28-41, MAE 17.63) is still elevated before settling to a
stable ~$12 MAE from block 4 onward — this specific model configuration takes roughly
a month of refit cycles to stop being actively harmful.

**Part 2: a persistent gap survives even with the cold-start block excluded.**
Dropping folds 0-13 entirely and re-comparing on the identical remaining hours:

| | MAE | RMSE | capture ratio |
|---|---|---|---|
| 90-day + load (same hours) | 11.190 | 24.001 | 0.737 |
| 180-day + load (cold-start block excluded) | 11.976 | 24.807 | 0.701 |

Still worse on every column, just less dramatically (MAE +7%, capture −4.9pp instead
of the raw run's confounded numbers). Two untested candidate causes, not yet
distinguished: `epochs=60` was never re-tuned for a training set twice the size, so the
180-day model may simply be under-converged rather than better-informed; or the extra
months pull in more stale/less-representative grid conditions (seasonal mix, load
growth) that dilute signal from data near the forecast date rather than adding useful
spike diversity. Either way, the practical conclusion for this project is the same:
**more training data is not free here** — it costs training budget or recency, and in
this run it paid both costs without delivering the multi-spike benefit it was tested
for.

## 2026-08-31 — spike-weighted MSE: full-fold result is a clear net loss

**What changed.** `torch_lstm.py` gained a module-level `weighted_mse_loss(pred,
target, price_mean, price_std, threshold, alpha)` that upweights squared error on
hours where the true (unscaled) price exceeds a threshold: `weight = 1 + alpha *
max(0, price - threshold)`, so the penalty grows linearly with how far above
threshold the true price is, not just whether it is. `TorchLSTMForecaster` gained
`spike_alpha` and `spike_quantile` constructor args; the threshold is set from the
training fold's own `spike_quantile` (default 0.95) price, so it adapts fold to fold
rather than being a fixed dollar figure. Validation loss (used for early stopping) is
deliberately left as plain MSE — only the training objective changes. `run_models.py`
gained a `--spike-alpha` flag, `tf_tcn` untouched (scope kept to the LSTM).

**Quick check on two canonical folds first** (`scripts/spike_weight_quick_test.py`,
`scripts/plot_spike_weight_comparison.py` -> `results/spike_weight_comparison.png`):
fold 38 (the $2,215 spike) and fold 156 (the calmest day). At alpha=0.01, both folds
were nearly indistinguishable from the plain-MSE baseline. At alpha=0.05, fold 38 was
still flat — weighting a single fold's loss more doesn't fix the lack of an
informational edge over the naive baseline — and fold 156 got *flatter*, which read
as a possible win (less noise-chasing) but was only two folds' worth of evidence.

**Full 640-fold real run at alpha=0.05, identical settings to the existing baseline
(`train_days=90`, `refit_every=14`, `epochs=60`, `lookback=168`).** MAE 15.361 vs
baseline 12.59 (+22%), RMSE 40.886 vs 39.45, dispatch capture ratio 0.343 vs
0.718 — roughly half the battery-arbitrage profit realized. Spike recall actually
*fell* slightly (0.165 vs 0.246 baseline) despite the loss explicitly upweighting
spike hours. This is a clear net loss on every metric that matters, not a mixed
result.

**Per-fold breakdown confirms it's broad, not one bad block**
(`scripts/plot_spike_weight_all_folds.py` -> `results/experiments/spike_alpha05/all_folds_summary.png`,
`scripts/plot_spike_weight_fold_extremes.py` -> `results/experiments/spike_alpha05/{best,worst}_folds.png`,
`fold_comparison.csv`). Of 640 folds, only 171 (27%) improved; 469 (73%) got worse;
mean improvement -2.77. The histogram of per-fold improvement is skewed hard negative
— a long tail of folds losing $20-40 of MAE against a much thinner positive tail. The
baseline-vs-weighted MAE scatter shows where the damage concentrates: the single most
extreme fold (fold 38, baseline MAE ~255) sits almost exactly on the y=x line —
spike-weighting did essentially nothing to the one event it was built to fix — while
the folds pushed furthest above the line (weighting made them worse) are
low-to-mid-MAE, ordinary days. The mechanism matches the two-fold read: upweighting
spike hours in the loss makes the model generally more damped/hedging, which barely
touches genuine extreme events (still no informational edge to exploit) but actively
hurts the much larger population of days with ordinary, moderate price movement.

**Takeaway:** reweighting the existing MSE objective doesn't help the LSTM predict
spikes it has no informational basis for predicting; it just trades away accuracy on
the days it already knew how to handle reasonably well. The fix for spike prediction
is more likely to be information (more features, longer/multi-spike training windows)
than a training-objective change.

## 2026-08-30 — past load as a model input: tested, mixed result with a clear cause

**What changed.** `build_channels` gained an `exog` parameter (extra past-value
columns appended after price, before calendar); `prepare_training_arrays` now fits
one `StandardScaler1D` per scaled column instead of one hardcoded to column 0;
`TorchLSTMForecaster` / `TFTemporalCNNForecaster` gained an `exog` constructor arg
that passes through; `PeriodicRefit._refresh_inputs` rebuilds and rescales all scaled
columns on refresh, not just price. `run_models.py` gained a `--exog` flag. This
closes the "past load is untested" open question above — the architecture only ever
consumed the lookback window, so past load was never a leakage risk, just unimplemented.

**Result: `torch_lstm --exog load`, full 640-fold real-ERCOT run, identical settings
to the existing baseline (`train_days=90`, `refit_every=14`, `epochs=60`,
`lookback=168`).** Baseline (no load) MAE 12.59, RMSE 39.45. With load: MAE 13.03
(+3.5%), RMSE 39.88 — essentially a wash to slightly worse on average. But
spike recall rose 0.246 -> 0.293, spike precision fell 0.353 -> 0.332, and dispatch
capture ratio (share of the oracle battery-arbitrage profit realized) rose
0.718 -> 0.728. Load makes the model react more to real demand-driven spikes at the
cost of some extra false alarms — not a clean win, not a clean loss.

**Per-fold breakdown surfaces the real story
(`scripts/plot_load_fold_extremes.py`** -> `results/experiments/load_90d/best_folds.png`,
`results/experiments/load_90d/worst_folds.png`, `results/experiments/load_90d/fold_comparison.csv`).
Ranking all 640 folds by `mae_base - mae_load`, the 10 worst folds are dominated by
one bad training origin: folds 50, 51, 52, 53, 55 (5 of the 10 worst) all come from
the model refit at fold 42, whose 90-day training window (2024-02-12 to 2024-05-12)
contains the single worst spike in the dataset — $2,215.08/MWh on 2024-05-08, at a
load of 64,149 MW. That block's mean improvement is -9.06, far worse than any other
block, confirming this is one bad model reused across 14 folds, not 5 independently
bad forecasts (visible in the plot as five near-identical overshoot shapes, pink
peaking near $210 while actual stays under $90).

**Root cause, verified by retraining origin 42 directly and comparing to the actual
load on the affected days:** load on the forecast days two weeks later (2024-05-20 to
05-25) reached 67,700-73,500 MW — *higher* than the 64,149 MW at the training spike —
while actual price stayed under $90. The model appears to have learned "load this
high implies a $2,000+ spike" from a training window containing exactly one such
event, then extrapolated another mega-spike when load climbed past that level again
for an ordinary reason (rising early-summer demand), which never came. Validation
loss does not catch this: best_val was 36.999 for the `+load` model vs 40.100 for
`no-load` on the same window — the `+load` model looked *better* by its own training
metric while being badly miscalibrated on the thing that mattered. In reality, a
$2,000+ ERCOT spike requires high load *and* something else to break (thin reserves,
an outage, a transmission constraint) — load alone is necessary but not sufficient,
and a single training example can't teach a model that distinction.

Not every block showed this pattern — block 56 and block 140 each contain *both* one
of the best folds and one of the worst, so day-to-day variation in how well the frozen
model's training data resembles that day's real conditions is a real, separate effect
on top of the one-off block-42 failure.

## 2026-08-25 — actual-vs-predicted plot done, new finding

**`scripts/plot_prediction_comparison.py`** — `results/prediction_comparison.png`.
Two panels: fold 38 (worst spike, actual $2,215) and fold 156 (calmest day, actual
range $16-29), actual/naive/LSTM/TCN together on each.

**New finding, verified across all 11 calm folds (actual range < $15), not just
fold 156:** naive's MAE on calm days is $5.52, well below its $11.55 overall average
— it does best exactly when nothing unusual is happening, as expected. The LSTM's
calm-day MAE is **$16.58 — worse than its $12.59 overall average.** It isn't only
failing to react to spikes; on the easiest days in the dataset it actively chases
noise that isn't there (visible in the plot: temporal CNN swings to $82 on an actual
range of $16-29). TCN's calm-day MAE (11.83) is better than its overall (14.16), so
this specific pattern is LSTM-specific, not shared by both neural models. [2026-09-15:
that 14.16 no longer reproduces — `tf_tcn` is not deterministic under re-run and now
scores 13.97; see the 2026-09-15 entry. The comparison's direction still holds, since
11.83 is below either figure, but the exact number is a single draw.]
- Session covered `torch_lstm` and `tf_tcn` fully (gates, shapes, dilation and its
  receptive-field gap, training loops, Adam, clipping, early stopping) and ran a real
  ablation: retrained fold 28's LSTM with gradient clipping disabled and compared both
  against fold 38. Clipping has a small, real, secondary effect (visible in the 17:00-19:00
  ramp) but isn't the cause of the flat spike prediction — removing it entirely still tops
  out around 61 against an actual of 2,215. The dominant cause remains MSE training with
  no informational edge over the naive baseline.

## 2026-08-25 — weight decay: systematic check + updated plot

Followed up the fold-156-only weight_decay=1e-4 result with a full sweep across all
9 distinct model instances backing the 11 calm folds (`weight_decay_sweep.py`, not yet
moved into `scripts/` — currently in scratch). Mean MAE across those 11 folds: 16.58
(no decay) -> 15.09 (decay), a real but modest ~9% improvement, not the ~43% fold-156
alone suggested. Helped in 7/11 folds, hurt in 4 — worst case fold 99, where MAE nearly
doubled (11.66 -> 21.08). 1e-4 is untested against other values; only shown to beat
zero, not shown to be the best choice.

Also checked the spike side, previously flagged as untested: retrained fold 38's
backing model (origin 28) with the same decay. MAE 255.14 (no decay) vs 256.41 (decay)
— a wash, as expected, since the spike-day flatness comes from no informational edge,
not overfitting, so a fix for the latter doesn't move the former.

**`scripts/plot_prediction_comparison_decay.py`** — `results/prediction_comparison_weight_decay.png`,
same two folds as the original plot with the decay LSTM added as a dashed line, original
file left untouched for comparison. Visually confirms the calm-day improvement but also
shows a real cost not obvious from the MAE number alone: the decay line is choppier in
the early, genuinely-flat morning hours (0-8) even as it fixes the larger afternoon
overshoot. Net improvement, not a clean fix.
