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

Moved to [OPEN.md](OPEN.md) on 2026-11-19: one running list of everything still open,
with finished items kept under "Done".

## 2026-12-03 — live forecasts vs. the backtest: revenue claim holds, "nothing beats naive on MAE" doesn't

**Why this ran.** The backtest's two headline claims come from replaying 640 past days.
The live job's forecasts are published before the prices they predict exist, so they
are a test the backtest can't have leaked into. This asks whether 14 live days look
like what the backtest said (OPEN item 11).

**Plan, agreed before computing.** All six live models on the same 14 days
(2026-11-18 to 2026-12-03, without 2026-11-28 and 2026-12-01, when no forecast was
made). Measures: MAE, and capture ratio as total revenue over total perfect-foresight
revenue. Agreement is judged on rankings, not levels, because MAE mostly tracks how
volatile prices were. Uncertainty: paired day-by-day bootstrap
(`scripts/bootstrap_compare.py --block 1`, 5,000 draws, seed 0); a gap whose 95% range
crosses zero is "can't tell", neither agreement nor disagreement. Ten gaps:
`ridge_ercot` against each other model on capture ratio, and each learned model against
`seasonal_naive_24h` on MAE. Live `torch_lstm` is fed past load and temperature, so its
backtest counterpart is the mean of the two load + temp_c runs (2026-09-09 entry: MAE
12.67, capture ratio 0.738), not the README's prices-only row.

**Expected (written 2026-12-03, before computing):** `ridge_ercot` has the highest
capture ratio of the six live models, and no model beats `seasonal_naive_24h` on MAE by
a gap whose 95% range excludes zero. With 14 days, most gaps should read "can't tell".
The backtest is contradicted if any model's capture ratio is clearly above
`ridge_ercot`'s, or any model clearly beats naive on MAE.

**Result.** `python -m scripts.live_bootstrap_files --start 2026-11-18 --end 2026-12-03
--out results/experiments/live_14d` rebuilds each model's hourly forecasts and actuals
and reproduces `scores.csv`'s MAE and revenue exactly for every model. Gaps are from
`scripts/bootstrap_compare.py --block 1` on those files; "worse"/"better" means the 95%
range excludes zero.

| Model | MAE ($/MWh) | Capture ratio | Capture vs `ridge_ercot`, 95% range | MAE vs naive, 95% range |
|---|---|---|---|---|
| gbm_ercot | 5.53 | 0.838 | +0.027 [−0.019, +0.101] can't tell | −2.56 [−4.25, −1.04] better |
| ridge_ercot | 7.87 | 0.810 | – | −0.22 [−2.88, +2.94] can't tell |
| ridge | 6.56 | 0.796 | −0.015 [−0.147, +0.116] can't tell | −1.53 [−3.07, −0.10] better |
| seasonal naive 24h | 8.09 | 0.692 | −0.118 [−0.308, +0.095] can't tell | – |
| gbm | 7.60 | 0.648 | −0.162 [−0.295, −0.008] worse | −0.49 [−2.49, +1.29] can't tell |
| torch_lstm | 9.86 | 0.581 | −0.229 [−0.379, −0.085] worse | +1.77 [−0.03, +3.57] can't tell |

Perfect-foresight revenue over the 14 days was $1,109.55 for every model (same prices).

**Verdict against the prediction.** Claim (a) holds under the agreed rule: `gbm_ercot`'s
capture ratio is higher than `ridge_ercot`'s, but the gap can't be told from zero, and
`ridge_ercot` is clearly ahead of `gbm` and `torch_lstm`. Claim (b) is contradicted on
these 14 days: `gbm_ercot` and prices-only `ridge` both beat naive on MAE with ranges
that exclude zero.

**Caveats (interpretation, not findings).** A day-by-day bootstrap understates
uncertainty when neighbouring days are alike; the backtest moved to 14-day blocks for
that reason, and six smaller verdicts didn't survive (2026-11-19 entry). Ridge's upper
bound of −0.10 is close enough to zero that it may not survive blocks either. With ten
comparisons at 95%, one false "better" or "worse" somewhere is quite likely. Ridge's
lower MAE than `ridge_ercot` (6.56 against 7.87) is also within chance: the direct gap
is −1.31, 95% [−4.51, +1.67].

## 2026-11-19 — net load as one input: small gains for both models, ridge still the best revenue model

**Why this ran.** The 2026-11-16 entry guessed that price is close to a straight-line
function of load minus wind and solar, which would explain why ridge uses ERCOT's
forecasts so well. This tests the forecast version of that quantity directly. Net load
here is `net_load_fc = load_fc - wind_fc - solar_fc`, added to
`data/ercot_2024_2025_fc_ercot.parquet` by `scripts/add_ercot_forecasts.py`. All three
forecasts come from the same posting before 10:00 the day before, so net load inherits
the same as-of rule and adds no new leakage. Across the 17,521 hours it averages
33,900 MW, and it goes below zero in 50 hours, as low as -5,634 MW, when ERCOT forecast
more wind and solar than load. My reading is that the wind and solar forecasts are of
what could be produced, not what's used, but I haven't checked ERCOT's definitions.

**What I expected, written down before seeing any result.** Adding net load next to
the three forecasts gives ridge nothing new, because net load is one particular choice
of weights (+1, -1, -1) on columns it already has. Using it in their place is a real
test, since it forces a GW of wind or solar to count exactly as much as a GW less of
load. My guess was that this would make very little difference. Trees split on one
column at a time, so for gradient boosting net load does add something: one split
instead of several. So three runs: ridge with net load instead of the three, gradient
boosting with net load instead of the three, and gradient boosting with all four.

**Checking the baseline first.** I reran `ercot_fc_ridge` and `ercot_fc_gbm` on the
rebuilt file (`netload_baseline_rerun`). All 15,360 hourly predictions matched for both
models, with a largest difference of 0.0, so the new column changes nothing on its own.

**The rule, set before looking.** Each run against the same model with the three
forecasts, by `scripts/bootstrap_compare.py` at `--block 7` and `--block 14`, and a
verdict only counts if it holds at both, as in the block bootstrap entry below.

| model | folder | MAE | RMSE | precision | recall | F1 | capture |
|---|---|---|---|---|---|---|---|
| ridge + three forecasts | `ercot_fc_ridge` | 12.346 | 38.460 | 0.426 | 0.600 | 0.498 | 0.929 |
| ridge + net load | `netload_ridge` | 12.000 | 38.462 | 0.458 | 0.603 | 0.521 | 0.926 |
| gradient boosting + three forecasts | `ercot_fc_gbm` | 11.473 | 46.142 | 0.430 | 0.665 | 0.522 | 0.849 |
| gradient boosting + net load | `netload_gbm` | 11.457 | 47.902 | 0.486 | 0.714 | 0.578 | 0.867 |
| gradient boosting + three + net load | `netload_gbm_plus3` | 11.595 | 48.673 | 0.469 | 0.710 | 0.565 | 0.886 |

Command for each new run:
`python -m scripts.run_models --real --data data/ercot_2024_2025_fc_ercot.parquet --models ridge --future-exog net_load_fc`
(and `--models gbm`, and `--models gbm --future-exog load_fc wind_fc solar_fc net_load_fc`),
each with its own `--out`. Code at bb80ba2 plus the one-line change to
`scripts/add_ercot_forecasts.py`.

**Results.** Ridge with net load is better on MAE (-0.347, 95% range -0.698 to -0.043
with 7-day blocks, -0.743 to -0.031 with 14) and spike precision (+0.032, +0.009 to
+0.056 at 14). Nothing else can be told apart, including capture (-0.003, -0.030 to
+0.015). Gradient boosting with net load instead of the three is better on spike
precision (+0.056, +0.016 to +0.090 at 14) and F1 (+0.056, +0.019 to +0.087), and
nothing else counts; its capture gain of +0.017 has a range of -0.014 to +0.047.
Gradient boosting with all four is better on F1 (+0.043, +0.004 to +0.070) and capture
(+0.036, +0.012 to +0.062). Its precision gain passes at 7 days but not at 14, so it
doesn't count. Neither gradient boosting run's RMSE change counts, though both point
the worse way (+1.76 and +2.53), as it did when the three forecasts first went in.

**Is ridge still ahead?** Ridge with net load against gradient boosting with all four,
the best gradient boosting run on revenue: ridge is better on capture (+0.040, +0.015
to +0.069 at 14) and RMSE (-10.2, -22.2 to -0.6), and worse on recall (-0.107, -0.191
to -0.029). MAE, precision and F1 can't be told apart. That's the same picture as
2026-11-16: ridge earns more, gradient boosting catches more spikes.

**Ridge's weights.** To see whether my guess rested on anything, I refitted both ridge
models on every training window and read off their weights on the forecasts, in $/MWh
per GW of forecast (`python -m scripts.ridge_forecast_weights`). In all 640 fits the
three-forecast model gives load a positive weight and wind and solar negative ones, but
not equal ones: the medians are +1.93 for load, -1.11 for wind and -1.28 for solar.
Load's weight also moves the most over time, from 4.98 in the first quarter of 2024 to
0.99 in the last of 2025. So the three-forecast fits don't land on equal and opposite
weights, and forcing them to still forecast better on MAE. If the freer model also fits
its own training window better, which I haven't checked, that's what overfitting looks
like. My guess is that load's extra weight partly stands in for the time-of-day
features, since load and hour of day rise and fall together, but I haven't tested that
either. Comparing each model's error on its training window with its error on the test
days would (item 19 in `OPEN.md`).

**What this does and doesn't show.** Net load helps a little in every run, in a
different place for each model: typical-hour error for ridge, spike precision for
gradient boosting, and revenue only for gradient boosting with all four inputs. The
ranking doesn't change. My guess that net load in place of the three would barely move
ridge was right on revenue and wrong on MAE. Net load is still a straight line here, and
price rises much faster than that once the expensive plants are needed, so a curved
version is the obvious next try (item 18). Same caveats as before: one test period,
one setting per model, no tuning, and nothing here in the live job yet.

## 2026-11-19 — block bootstrap: the revenue result holds, six smaller verdicts don't

**Why this ran.** The 2026-11-16 entry judged every comparison with a bootstrap that
redraws the 640 test days one at a time, as if each day were independent. They aren't -
prices run in spells of similar weather that last days to weeks, so a bad week for one
model counts as seven separate pieces of evidence when it's really closer to one. That
makes the 95% ranges too narrow, and the open question was by how much.

**What changed.** `scripts/bootstrap_compare.py` now takes `--block N`. Instead of
drawing 640 single days, each redraw picks random start days and takes N days in a row
from each, joining them end to end (92 blocks of 7, or 46 of 14) and trimming to 640.
The test period is treated as a loop, so a block that starts near the end wraps round to
the first days - otherwise the last few days would get drawn less often than the rest.
That's a circular block bootstrap. `--block 1` draws exactly the same random numbers as
the old code, and it reproduced all nine comparisons from 2026-11-16 to the last
decimal. The test days run 2024-03-31 to 2025-12-30 with no gaps, so N days in a row
really is N calendar days.

**The rule, set before looking.** Same seed (0) and 5,000 redraws as before, at blocks
of 7 and 14 days, and a verdict only counts if it holds at both. Seven because a week
covers the weekday-weekend cycle, fourteen as a check that seven isn't too short. Each
comparison is `python -m scripts.bootstrap_compare OLD.parquet NEW.parquet --block 7`
(and `--block 14`) on the same folders as the 2026-11-16 entry.

**Results.** Of the 54 verdicts (9 comparisons, 6 metrics each), 33 passed with single
days and 27 pass at both block lengths. Nothing that failed before passes now. The six
that drop:

| comparison | metric | 95% range, 1-day | 7-day | 14-day |
|---|---|---|---|---|
| ridge + ERCOT vs ridge | MAE | -1.310 to -0.317 | -1.576 to +0.000 | -1.692 to +0.107 |
| LSTM + ERCOT seed 1 vs its baseline | RMSE | -2.746 to -0.521 | -3.017 to +0.050 | -3.307 to +0.531 |
| ridge + ERCOT vs LSTM + ERCOT seed 0 | MAE | -1.377 to -0.077 | -1.550 to +0.087 | -1.638 to +0.183 |
| ridge + ERCOT vs LSTM + ERCOT seed 0 | recall | +0.009 to +0.143 | -0.003 to +0.163 | -0.012 to +0.178 |
| ridge + ERCOT vs LSTM + ERCOT seed 1 | F1 | +0.019 to +0.110 | +0.002 to +0.132 | -0.006 to +0.140 |
| ridge + ERCOT vs gradient boosting + ERCOT ("worse") | recall | -0.122 to -0.013 | -0.130 to -0.001 | -0.132 to +0.000 |

The last two pass at 7 days but not 14, so under the rule they don't count. Ridge's MAE
gain over plain ridge is right on the edge at 7 days - the top of the range is +0.0005.

Every capture result holds. Ridge + ERCOT's lead over every other model, with 14-day
blocks: +0.076 to +0.186 over naive, +0.054 to +0.110 over gradient boosting + ERCOT,
+0.052 to +0.113 and +0.058 to +0.132 over the two LSTM seeds. So the low end across
those comparisons is +0.052, down from +0.056. Each model's own capture gain from the
forecasts holds too, the weakest being LSTM seed 1 at +0.034 to +0.137.

**What this does and doesn't show.** The error measures widened much more than capture
did. Ridge + ERCOT's MAE gap to naive went from -0.15 to +1.68 with single days to -0.85
to +2.59 with 14-day blocks, and gradient boosting's from -1.08 to +0.99 to -1.97 to
+2.21, while the capture ranges moved by a few thousandths. My guess is that big price
misses come in runs - a hot week is hard on every day of it - while a battery's revenue
gap from one day to the next is closer to independent, but I haven't tested that.
Looking at how correlated each metric's daily difference is from one day to the next
would. Fourteen days is still a guess at how long the spells last, and I didn't try
longer blocks: with 640 days there are only 46 blocks of 14, so there's less to redraw.
Still one test period and one setting per model.

## 2026-11-16 — ERCOT's forecasts in ridge and gradient boosting: ridge is now the best revenue model

**Why this ran.** The 2026-11-13 entry showed ERCOT's load, wind and solar forecasts
help the LSTM a lot on spikes and revenue. The obvious question was whether that's the
inputs or the LSTM, so I gave the same three forecasts to ridge and gradient boosting.
Each goes in as an extra feature on the row of the hour it forecasts, next to the
existing calendar and lagged-price features. `GBMForecaster` and
`LinearRegressionForecaster` in `src/gbm.py` now take `future_exog`, and `predict` gets
the forecast day's values through `known_future`, the same way the LSTM does. It stops
with an error if they don't line up with the forecast hours, because both models would
otherwise carry on quietly with missing values. Neither model gets temperature, so the
only change is the three forecasts. Command: `--models ridge` and `--models gbm`, each
with `--future-exog load_fc wind_fc solar_fc`, on
`data/ercot_2024_2025_fc_ercot.parquet`. Test days are 2024-03-31 to 2025-12-30, 640 of
them.

**Checking the baseline first.** I reran plain ridge and gradient boosting on the new
data file (`gbm_ridge_rerun`). Both matched `baseline_640` exactly, and all 15,360
gradient boosting predictions were identical.

**A new rule, set before looking.** Ridge and gradient boosting give the same answer
every run, so the seed rule from the LSTM entry doesn't apply - there's no seed spread
to beat. What's left is luck in which days ended up in the test set.
`scripts/bootstrap_compare.py` does a paired bootstrap: it redraws the 640 test days
with replacement 5,000 times, scores both runs on the same redrawn days, and takes the
middle 95% of "new minus old". A difference only counts if that range doesn't include
zero. It uses a fixed seed, so it reproduces.

| model | folder | MAE | RMSE | precision | recall | F1 | capture |
|---|---|---|---|---|---|---|---|
| ridge | `gbm_ridge_rerun` | 13.152 | 41.170 | 0.402 | 0.358 | 0.379 | 0.839 |
| ridge + ERCOT forecasts | `ercot_fc_ridge` | 12.346 | 38.460 | 0.426 | 0.600 | 0.498 | 0.929 |
| gradient boosting | `gbm_ridge_rerun` | 12.788 | 42.996 | 0.353 | 0.469 | 0.403 | 0.732 |
| gradient boosting + ERCOT forecasts | `ercot_fc_gbm` | 11.473 | 46.142 | 0.430 | 0.665 | 0.522 | 0.849 |
| LSTM + ERCOT forecasts, seed 0 | `ercot_fc_compact` | 13.091 | 38.872 | 0.345 | 0.525 | 0.417 | 0.849 |
| LSTM + ERCOT forecasts, seed 1 | `ercot_fc_compact_seed1` | 12.790 | 38.348 | 0.347 | 0.581 | 0.434 | 0.836 |
| seasonal-naive | `baseline_640` | 11.548 | 49.881 | 0.458 | 0.458 | 0.458 | 0.803 |

**Each model against itself without the forecasts.** Ridge is better on MAE (-0.81,
95% range -1.31 to -0.32), RMSE, recall (+0.24), F1 and capture (+0.090, range +0.061
to +0.124). Precision went up 0.024 but the range is -0.036 to +0.077, so I can't
tell it apart from no change. Gradient boosting is better on MAE (-1.32, range -2.19
to -0.40), precision (+0.077), recall (+0.20), F1 and capture (+0.117, range +0.077 to
+0.167). Its RMSE went up 3.15, but the range is -2.81 to +10.26, so that's not a real
worsening either. The range is lopsided towards worse, which fits a few days with very
big misses, but I haven't looked at which days. I also ran the bootstrap on the two
LSTM seeds against their own baselines: both pass on recall, F1 and capture, neither
on MAE or precision, and RMSE passes for seed 1 but not seed 0. That's the same verdict
as the seed rule in the 2026-11-13 entry except for RMSE, where the bootstrap is
stricter.

**Across models.** The same script works on any two runs over the same days, so I
compared the models with each other too. "Better" means the first-named model.

| comparison | MAE | RMSE | precision | recall | F1 | capture |
|---|---|---|---|---|---|---|
| ridge + ERCOT vs seasonal-naive | - | better | - | better | - | better, +0.127 |
| gradient boosting + ERCOT vs seasonal-naive | - | - | - | better | better | - |
| ridge + ERCOT vs LSTM + ERCOT seed 0 | better | - | better | better | better | better, +0.081 |
| ridge + ERCOT vs LSTM + ERCOT seed 1 | - | - | better | - | better | better, +0.093 |
| ridge + ERCOT vs gradient boosting + ERCOT | - | better | - | worse | - | better, +0.080 |

**What this does and doesn't show.** The forecasts help all three models, so most of
the LSTM's gain in the last entry was the inputs, not the LSTM. Ridge, a straight-line
fit, uses them best for revenue, and its capture beats every other model by more than
luck: the low end of the range is at least +0.056 in every comparison. My guess is
that over most hours price is close to a straight-line function of load minus wind and
solar, so ridge doesn't need anything fancier, but I haven't tested that. Gradient
boosting catches the most spikes (recall 0.665) but earns less from them, maybe because
it picks the charging hours less well - also untested. Its MAE of 11.47 is lower than
naive's 11.55, but the range is -1.08 to +0.99, so I can't claim any model beats naive
on MAE. Ridge's MAE gap to naive is within luck too now (+0.80, range -0.15 to +1.68).
All of this is one test period with one set of settings per model and no tuning, and
the bootstrap treats days as independent, which probably makes the ranges a bit narrow
(see open questions). **Update 2026-11-19:** with days redrawn in 7- and 14-day
blocks, six verdicts no longer count, including ridge's MAE gain over plain ridge;
every capture result holds (entry above).

## 2026-11-13 — ERCOT's own load, wind and solar forecasts: a big gain on spikes and revenue, none on MAE

**Why this ran.** The temperature forecast didn't help (2026-10-07 entry below), and I'd
argued that temperature is a weak stand-in for what actually moves day-ahead prices. So
this gives the LSTM ERCOT's own forecasts for the forecast day instead: load (the
in-use model for each hour, report np3-565-cd), wind (STWPF, np4-732-cd) and solar
(STPPF, np4-737-cd), each taken from the last posting before 10:00 Central on the day
before, i.e. what a trader would have had at the bid deadline. Fetching and the as-of
rule are in the 2026-11-12 entry. Same setup as the compact-calendar baseline, with the
three forecasts added to the known-ahead inputs:
`--exog load temp_c --future-exog temp_c_fc load_fc wind_fc solar_fc --future-calendar compact`,
plus `--seed 1`, on `data/ercot_2024_2025_fc_ercot.parquet` (built by
`scripts/add_ercot_forecasts.py`), commit d1942d2.

**Checking the baseline first.** Before comparing against the stored baseline I reran
`future_cal_fc_compact` on today's code (`future_cal_fc_compact_rerun`). Every metric
and all 15,360 hourly predictions matched the 2026-10-07 run exactly, so both stored
seeds are used as the baseline below.

**The rule, set before running.** It only counts as a win on a metric if both new seeds
beat both baseline seeds, since two seeds of one configuration have differed by 0.25
MAE.

| configuration | folder | seed | MAE | RMSE | spike recall | spike precision | capture |
|---|---|---|---|---|---|---|---|
| baseline (temp forecast) | `future_cal_fc_compact` | 0 | 12.962 | 39.333 | 0.204 | 0.387 | 0.713 |
| baseline (temp forecast) | `future_cal_fc_compact_seed1` | 1 | 13.082 | 40.094 | 0.233 | 0.324 | 0.753 |
| + ERCOT forecasts | `ercot_fc_compact` | 0 | 13.091 | 38.872 | 0.525 | 0.345 | 0.849 |
| + ERCOT forecasts | `ercot_fc_compact_seed1` | 1 | 12.790 | 38.348 | 0.581 | 0.347 | 0.836 |
| seasonal-naive, for reference | `baseline_640` | - | 11.548 | 49.881 | 0.458 | 0.458 | 0.803 |

**Result.** Spike recall, capture and RMSE pass the rule easily. Recall goes from about
0.22 to 0.55, so the model now catches over half the hours above $67.20 rather than
about one in five. Capture goes from 0.73 to 0.84 on average, and RMSE from 39.7 to
38.6. MAE doesn't pass: seed 1 is the best of the four at 12.79, but seed 0 is worse
than the seed 0 baseline, so it's a tie within seed noise. Spike precision doesn't
pass either, at about 0.35 it sits between the two baselines. The model flags a lot
more spike hours than before and catches far more real ones, but about the same share
of its flags are wrong.

**Against seasonal-naive.** This is the first LSTM run that beats yesterday's prices on
capture (0.84 against 0.80) and on spike recall (0.55 against 0.46). It still loses on
MAE (12.9 against 11.5) and on spike precision (0.35 against 0.46), so the README
headline that naive wins on typical hours still holds.

**What this does and doesn't show.** It fits the idea that the model can now see tight
hours coming, when low wind and solar meet high load, which yesterday's price and
today's temperature can't tell it. That's my reading, I haven't broken the gain down by
input or by type of day. Two seeds can't pin down the size of the gain exactly, but the
change in recall and capture is several times the gap between seeds. Not tested yet:
the same inputs in gradient boosting, net load (load minus wind minus solar) as one
input instead of three, and whether it holds up in the live job.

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

## 2026-10-07 — temperature forecast with a compact calendar: no measurable benefit

**Why this ran.** The one earlier run with the day-ahead temperature forecast
(`future_cal_fc`, variant B) had the highest capture of any LSTM run, 0.763, but it was
a single seed and it carried the full 168-input calendar that the 2026-10-06 entry
showed to be harmful. This reruns it with the compact calendar on two seeds:
`--exog load temp_c --future-exog temp_c_fc --future-calendar compact`, plus `--seed 1`.

| configuration | folder | seed | MAE | RMSE | spike recall | spike precision | capture |
|---|---|---|---|---|---|---|---|
| old architecture | `load_temp_90d` | 0 | 12.545 | 39.357 | 0.279 | 0.343 | 0.737 |
| old architecture | `load_temp_90d_seed1` | 1 | 12.799 | 39.208 | 0.281 | 0.345 | 0.739 |
| compact calendar | `future_cal_compact` | 0 | 12.768 | 39.689 | 0.258 | 0.334 | 0.730 |
| compact calendar | `future_cal_compact_seed1` | 1 | 13.148 | 39.417 | 0.284 | 0.319 | 0.726 |
| compact calendar + forecast | `future_cal_fc_compact` | 0 | 12.962 | 39.333 | 0.204 | 0.387 | 0.713 |
| compact calendar + forecast | `future_cal_fc_compact_seed1` | 1 | 13.082 | 40.094 | 0.233 | 0.324 | 0.753 |
| full calendar + forecast (variant B) | `future_cal_fc` | 0 | 13.435 | 40.039 | 0.257 | 0.294 | 0.763 |

**Result.** Nothing improves. Capture averages 0.733 with the forecast against 0.728
without it and 0.738 for the old architecture; MAE averages 13.02 against 12.96 and
12.67. Spike recall is somewhat lower with the forecast (0.20, 0.23) than without
(0.26, 0.28). Capture with the forecast moves by 0.04 between two seeds, which is as
large as the gain variant B appeared to show, so that 0.763 is best read as noise.

**What this does and does not show.** Two seeds per configuration cannot rule out a
small effect in either direction. It does show there is no case for moving the
known-ahead architecture into the live job as it stands: neither tomorrow's calendar
nor tomorrow's temperature forecast makes the LSTM measurably better.

**Context: where seasonal-naive wins and loses.** From the headline run's predictions
(`baseline_640`, seasonal_naive_24h against torch_lstm, 15,360 hours; spike hours are
those at or above the 95th percentile of actual price, $67.20):

| | seasonal-naive | LSTM |
|---|---|---|
| median absolute error | 4.89 | 7.16 |
| MAE, non-spike hours (95%) | 8.14 | 9.49 |
| MAE, spike hours (5%) | 76.35 | 71.48 |
| RMSE | 49.88 | 39.45 |
| days with the lower MAE | 65% | 35% |
| std of predictions (actual: 41.5) | 41.5 | 17.5 |

Naive is better on typical hours and worse on the largest misses. Its predictions have
the real spread because they are real prices, where the MSE-trained LSTM's vary less
than half as much. The rank correlation between one day's 24 hourly prices and the
previous day's has a median of 0.85, which is why yesterday's shape captures so much
battery revenue. A day-ahead price already reflects the market's view of load, wind,
solar and outages; the models here are asked to improve on that with past price, load
and temperature only, which is less than the market had.

## 2026-10-06 — known-ahead covariates: the calendar adds nothing; a stale-calendar bug; a head that was too wide

**What was built.** A route for information about the forecast day that is genuinely
known before it starts. `walk_forward(known_future_cols=...)` hands a forecaster only
the whitelisted columns of the horizon rows and refuses the price column outright.
`build_future_channels` and `make_future_windows` (`src/windowing.py`) build the
matching training block; `TorchLSTMForecaster` concatenates it onto the encoder's final
hidden state before the head; `PeriodicRefit` forwards it on reuse days. Two variants
were run: **A**, horizon calendar only, and **B**, calendar plus `temp_c_fc`
(Open-Meteo's day-ahead forecast vintage, `--future-exog temp_c_fc`).

**Comparator.** `load_temp_90d`: the same past inputs (`--exog load temp_c`) on the
pre-change architecture, run from `master`. Inputs are identical -- `data/ercot.parquet`
and `data/ercot_2024_2025.parquet` compare equal with `cmp`, and the `_fc` file differs
only by the added column. All runs: 640 folds, `train_days=90`, `epochs=60`,
`refit_every=14`. The seasonal-naive reference is MAE 11.548, capture 0.803; nothing
below beats it.

**Results, every run.** `scripts/run_models.py` gained `--seed` (default 0, torch_lstm
only) to measure run-to-run spread, which had never been done for the LSTM.

| run | folder | seed | MAE | RMSE | spike recall | spike precision | capture |
|---|---|---|---|---|---|---|---|
| old architecture | `load_temp_90d` | 0 | 12.545 | 39.357 | 0.279 | 0.343 | 0.737 |
| old architecture | `load_temp_90d_seed1` | 1 | 12.799 | 39.208 | 0.281 | 0.345 | 0.739 |
| A, **with the bug** | `future_cal` | 0 | 13.279 | 40.756 | 0.072 | 0.189 | 0.694 |
| A, **with the bug** | `future_cal_seed1` | 1 | 13.023 | 40.337 | 0.103 | 0.333 | 0.740 |
| A, fixed, full calendar | `future_cal_fixed` | 0 | 13.960 | 41.096 | 0.167 | 0.233 | 0.720 |
| A, fixed, full calendar | `future_cal_fixed_seed1` | 1 | 13.167 | 40.172 | 0.193 | 0.311 | 0.741 |
| A, fixed, compact calendar | `future_cal_compact` | 0 | 12.768 | 39.689 | 0.258 | 0.334 | 0.730 |
| A, fixed, compact calendar | `future_cal_compact_seed1` | 1 | 13.148 | 39.417 | 0.284 | 0.319 | 0.726 |
| B, full calendar | `future_cal_fc` | 0 | 13.435 | 40.039 | 0.257 | 0.294 | 0.763 |

Each row is `python -m scripts.run_models --real --models torch_lstm --exog load temp_c`
plus `--seed 1`, `--future-calendar compact` or `--future-exog temp_c_fc` as the row
says; the two original runs are `scripts/run_future_covariates_experiment.sh`.

**The first variant-A results were wrong: a stale calendar.** `PeriodicRefit` reuses a
trained model for 14 origins and refreshes its input window on each. It did not
refresh `_last_history_ts`, from which `TorchLSTMForecaster.predict` rebuilds the
horizon calendar when the harness passes no `known_future`. So on 13 of every 14
origins the calendar was built for the day after the last refit. The first forecast day
is a Sunday and 14 days is two weeks, so every refit lands on a Sunday: the model was
told every forecast day was a Sunday. Variant B was unaffected, because with a
`future_exog` column the calendar comes from the `known_future` frame's own index.

It was found from the predictions, not the code. Variant A under-predicted by about $4
on both seeds, which ruled out seed noise, and the split by day type showed where:

| run | mean prediction, weekdays | mean prediction, weekends | bias, weekdays |
|---|---|---|---|
| actual | 33.56 | 28.33 | |
| old architecture (seeds 0, 1) | 33.43, 33.85 | 30.04, 30.56 | -0.13, +0.29 |
| A with the bug (seeds 0, 1) | 28.10, 27.95 | 27.96, 28.17 | -5.47, -5.61 |
| A fixed, full calendar (seeds 0, 1) | 32.14, 32.31 | 27.69, 27.70 | -1.42, -1.25 |
| A fixed, compact calendar (seeds 0, 1) | 33.32, 33.18 | 29.41, 29.04 | -0.24, -0.38 |

(From each run's `predictions_torch_lstm.parquet`, split on `index.dayofweek >= 5`.)
Fixed in 673c69c. `tests/test_refit.py` runs a real LSTM through the wrapper over
several origins and asserts the calendar is built for the day being forecast; no
earlier test exercised the wrapper, the calendar-only path and more than one origin
together. The two buggy result folders are kept as a record and must not be cited as
measurements of the architecture.

**With the bug fixed, the full calendar still hurt, and the cause was head width.** The
block is 7 calendar values for each of 24 hours, so the head's first layer went from 64
inputs to 232: 10,752 extra weights, fitted from 1,674 training windows per refit. But
the 24 rows are consecutive hours, so all of them follow from the first. Summarising
the block as the first hour's row plus the last hour's `is_weekend` flag
(`compact_calendar`, `--future-calendar compact`: 8 inputs, 512 extra weights) carries
the same information, and spike recall and precision return to the old architecture's
level. The alternative explanation -- that an easily learned calendar input crowds out
attention to recent history -- is not supported: the compact model has the same
calendar available and its spike detection is unharmed.

**What is established.**

- The horizon calendar gives no benefit in either form. Compact is roughly level with
  the old architecture (MAE 12.77 and 13.15 against 12.55 and 12.80; capture 0.730 and
  0.726 against 0.737 and 0.739). The past window already carries calendar channels,
  so this was the expected outcome.
- The LSTM's seed-to-seed spread is not negligible: 0.25 MAE for the old architecture,
  0.38 with the compact calendar, 0.79 with the full one. Earlier single-run
  comparisons in this logbook that differ by less than that should be read with it in
  mind.

**What is not established.**

- Whether the temperature forecast helps. Variant B has the highest capture of any LSTM
  run (0.763), but it is one seed, and it carried the full 168-input calendar that
  damaged variant A. See open questions.
- Why the full calendar predicted weekends more accurately (27.7 against an actual
  28.3) than either the old architecture (30.3) or the compact one (29.2).

**A note on `temp_c_fc`.** Open-Meteo's forecast archive does not reach the start of
2024; `fill_missing_forecast` fills the leading gap with observed temperature. That gap
is the first 438 hours (to 2024-01-19 06:00), which lies inside the first training
windows and before the first forecast day (2024-03-31), so no scored horizon uses a
filled value.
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
