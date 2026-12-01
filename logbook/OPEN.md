# ERCOT price forecasting: everything still open

One running list for the whole project. One item per number, a line or two each. When
something is done, move it to "Done" at the bottom with the date and commit. Built
2026-11-19 from the "Open questions" section of `logbook/README.md` (now folded in
here), the project memory notes, and the work in progress on branch `block-bootstrap`.
"Checked" means confirmed against code, git, results or the live job's logs on
2026-11-19; "unchecked" means copied from notes only.

## Decisions waiting on Jack

2. **Promote `load + temp_c` LSTM to the README headline table?** It beats the headline
   no-exog LSTM on MAE/RMSE/capture (2026-09-09 entry) but costs 75% more fit time, and
   naive still wins on MAE. README table still shows the no-exog row (12.59). Checked.
3. **Rebuild the dataset on the Public API's actual load** instead of the settled
   report, so training and the live job share one source. Gap is 0.56%; costs a full
   re-baseline. Unchecked.
20. **Net load in the live job?** Which model, if any, gets `net_load_fc` in the daily
    job (2026-11-19 entry: net load improves ridge's MAE, and gradient boosting with
    all four has the best gradient boosting capture). The README mentions net load only once
    the live job uses it (Jack, 2026-11-20). Checked.

21. **Make the repo public** (audit of all 129 commits, both branches, and all 48 Actions
    run logs done 2026-11-20: no credentials, no personal details). Decided 2026-11-30:
    (a) past commits keep `jbirkin10@gmail.com` (already public in jbirkin.github.io
    and cubespecfit; a rewrite would change every hash); this repo's local git config
    now uses the noreply address. (b) committed the 10 run folders cited in the
    logbook plus `data/ercot_2024_2025_fc_ercot.parquet`; `block_bootstrap/` (an
    uncited one-off) stays uncommitted (1ea7263). (c) README fixes made: committed data
    path, LSTM capture 0.842, both seeds' fit times, softened battery-market claim,
    "capture ratio improves", test counts and missing scripts in Layout. Pushed
    2026-12-01 (d13d4cc). Next: Jack flips visibility, deletes Render's `GITHUB_TOKEN` and the token. Checked.

## Experiments to run

18. **Curved net load for ridge**: price climbs steeply once net load reaches the
    expensive plants, which one straight-line weight can't follow. Try a squared term
    or a hinge on `net_load_fc` (item 4 is done). Added 2026-11-19. Unchecked.
19. **Why net load helps ridge's MAE**: net load ridge beat three-forecast ridge on
    MAE (-0.35, holds at 7- and 14-day blocks) even though the three-forecast fits give
    load about 1.5x the weight of wind or solar, not equal and opposite. Guess:
    overfitting, with load's weight partly standing in for time of day. Test: compare
    each model's training error with its test error; weights from
    `scripts/ridge_forecast_weights.py`. Added 2026-11-19. Unchecked.
5. **Outages as an input**: capacity offline for maintenance or breakdowns. Needs the
   right ERCOT report, how far ahead it's known, and an as-of rule like the 10:00 one.
   Nothing in the code. Checked.
6. **The backtest gives `--exog` inputs a later cutoff than a trader would have.**
   `walk_forward` forecasts D+1 from history through the last hour of D for every
   column, but bids close at 10:00 on D (ERCOT Nodal Protocols Section 4, checked
   2026-10-07), so `--exog load temp_c` runs see ~14 hours of load and temperature that
   wouldn't exist at bid time. Price-only runs are unaffected; the live job lags by 24
   h. Size unmeasured; no later entry measures it. Checked.
7. **Re-read single-seed LSTM conclusions against the seed spread** (0.25 MAE between
   two seeds of one configuration): `load_90d`, `load_temp_90d`, `spike_alpha05`. Not
   re-read in any later entry. Checked.
8. **Deep models may be under-trained** rather than unsuited: `refit_every=14` over a
   90-day window is a small budget, so the gap to naive is a floor, not a ceiling.
   Unchecked.
9. **Spike-weighted loss alternatives**: alpha=0.05 was a clear net loss (2026-08-31).
   Untried: alpha between 0.01 and 0.05, asymmetric loss (penalise only under-prediction
   on spikes), quantile loss at a high percentile. Unchecked.
10. **Why `train_days=180` underperforms `train_days=90`** even without its cold-start
    block (2026-09-01): too few epochs for twice the data, or older months diluting the
    signal. An epoch sweep at 180 days would tell them apart. Unchecked.

## Live job

11. **Live comparison logbook entry** once `ridge_ercot` and `gbm_ercot` have ~14 scored
    days (first forecast was for 2026-11-18; with 2026-11-28 and 2026-12-01 missing,
    see items 22 and 23, the 14th scored day is 2026-12-03, scored by that day's run,
    provided no more days are missed). First run with them
    checked OK on 2026-11-17 (GitHub run 44165929789). Checked.
12. **14-day totals stay blank** ("-") for any model with fewer scored days than the
    others. Agreed 2026-11-17; revisit if a missed run leaves a model permanently short.
    Unchecked.
13. **Deprecation warnings in the live job** that say they will become errors: "The
    'generic' unit for NumPy timedelta is deprecated" at `scripts/refresh_data.py:59`,
    `:81` and `scripts/fetch_ercot_forecasts.py:80` (run 44165929789 log). A future
    NumPy or pandas upgrade could break the daily job. Cause not looked into. Checked.

22. **Run failure 2026-11-27, retry added**: the scheduled run (46063295205) stopped at
    "Refresh data" when ERCOT's Public Data API answered its first request with 403
    Forbidden. No forecast exists for 2026-11-28 for any model, and none can be made
    fairly now. Same credentials worked the next day; cause unknown (no ERCOT outage
    notice found; Black Friday looks coincidental). `with_retries` in `src/data.py` now
    retries every ERCOT API request after 2 and 5 minutes on 403, 429, 5xx, timeouts
    and connection errors. Watch whether a retry ever fires in the run logs. Checked.

23. **Run failure 2026-11-30, weather retry added**: the scheduled run (46545570870,
    started 18:29 Central, 12.5 h late) stopped at "Refresh data" when Open-Meteo's
    weather archive failed three times, the last a 60 s read timeout (the first two
    errors weren't logged). The old waits were only 2 and 4 s, and the ERCOT retry
    didn't cover it. No forecast exists for 2026-12-01. `load_weather` and
    `load_weather_forecast` now use `with_retries` (2 and 5 minutes) and print each
    failed try. A manual run on 2026-12-01 (46706824292, 11:45 Central) was started to
    forecast 2026-12-02 before its prices published. Checked.

## Housekeeping

14. **README's TF temporal CNN row predates the determinism fix** (0d98fed): one draw
    from the old nondeterministic code, never regenerated; run-to-run spread unknown.
    README:67 still says so. Checked.
15. **`results/` is a shared output folder**: `--out` defaults to `results`
    (`scripts/run_models.py:222`), so a run without `--out` overwrites the previous
    run's gitignored predictions. Has caused one data-consistency incident. Checked.

## Done (move items here with date and commit)

- **ERCOT's forecasts in the live job**: `ridge_ercot` and `gbm_ercot` added 2026-11-17
  (6fdab17, backfill d9b05df on `live-data`); first run checked the same day.
- **Historical load-forecast vintages**: the Public Data API archive serves every hourly
  posting back past 2023; fetched for 2024-2025 on 2026-11-12 (fetcher 5413b5e, logbook
  c5f21cf).
- **Block bootstrap** (was the logbook's "bootstrap treats days as independent"):
  `--block N` in `scripts/bootstrap_compare.py`; at 7- and 14-day blocks every capture
  result holds and six smaller verdicts drop. 2026-11-19 (62d2ad5).
- **Net load as one input** (was item 4): `net_load_fc` from ERCOT's load, wind and solar
  forecasts. Small gains in every run (ridge MAE, gradient boosting spike precision and
  F1, and capture for gradient boosting with all four inputs); ridge still the best
  revenue model. 2026-11-19 (7b7fc97).
- **Stale lines in `CLAUDE.md` and `README.md`** (were items 16 and 17): Phase 5 status,
  the worktree symlink, `known_future` on master, and ERCOT's forecasts as known-ahead
  inputs. 2026-11-20 (2ccbb58).
- **Live tab chart**: cumulative dollars replaced by captured share so far, with day
  counts, so models added later aren't shown as losing. 2026-11-20 (0bcd647).
