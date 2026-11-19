# ERCOT price forecasting: everything still open

One running list for the whole project. One item per number, a line or two each. When
something is done, move it to "Done" at the bottom with the date and commit. Built
2026-11-19 from the "Open questions" section of `logbook/README.md` (now folded in
here), the project memory notes, and the work in progress on branch `block-bootstrap`.
"Checked" means confirmed against code, git, results or the live job's logs on
2026-11-19; "unchecked" means copied from notes only.

## Decisions waiting on Jack

1. **Write up the block bootstrap.** `scripts/bootstrap_compare.py --block N` on branch
   `block-bootstrap` (uncommitted). Rerunning every 2026-11-16 comparison at 7- and
   14-day blocks: all capture claims hold (ridge + ERCOT still beats every model, low
   end +0.052), six smaller verdicts drop (ridge + ERCOT's MAE gain over ridge, LSTM
   seed 1's RMSE gain, ridge + ERCOT vs LSTM seed 0 on MAE and recall, vs seed 1 on F1,
   and "worse than gradient boosting on recall"). Needs a logbook entry, the README
   bootstrap sentence, and a commit. The run script and table are in the session
   scratchpad, so rerun if lost (a few minutes on 6 cores). Checked.
2. **Promote `load + temp_c` LSTM to the README headline table?** It beats the headline
   no-exog LSTM on MAE/RMSE/capture (2026-09-09 entry) but costs 75% more fit time, and
   naive still wins on MAE. README table still shows the no-exog row (12.59). Checked.
3. **Rebuild the dataset on the Public API's actual load** instead of the settled
   report, so training and the live job share one source. Gap is 0.56%; costs a full
   re-baseline. Unchecked.

## Experiments to run

4. **Net load as one input**: ERCOT's load forecast minus its wind and solar forecasts,
   as a single known-ahead column. Not built. (`src/features.py:49` already makes a
   net_load from past actuals when both columns are present; this would be the forecast
   version.) Checked.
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
    days (first forecast was for 2026-11-18, so about 2026-12-02). First run with them
    checked OK on 2026-11-17 (GitHub run 44165929789). Checked.
12. **14-day totals stay blank** ("-") for any model with fewer scored days than the
    others. Agreed 2026-11-17; revisit if a missed run leaves a model permanently short.
    Unchecked.
13. **Deprecation warnings in the live job** that say they will become errors: "The
    'generic' unit for NumPy timedelta is deprecated" at `scripts/refresh_data.py:59`,
    `:81` and `scripts/fetch_ercot_forecasts.py:80` (run 44165929789 log). A future
    NumPy or pandas upgrade could break the daily job. Cause not looked into. Checked.

## Housekeeping

14. **README's TF temporal CNN row predates the determinism fix** (0d98fed): one draw
    from the old nondeterministic code, never regenerated; run-to-run spread unknown.
    README:67 still says so. Checked.
15. **`results/` is a shared output folder**: `--out` defaults to `results`
    (`scripts/run_models.py:222`), so a run without `--out` overwrites the previous
    run's gitignored predictions. Has caused one data-consistency incident. Checked.
16. **Stale lines in `CLAUDE.md`**: "Phase 5 is in progress ... still needs a
    data-refresh script, the Live Forecast tab and deployment" (all done; README marks
    Phase 5 complete); "The worktree's `.venv` is a symlink" (worktree deleted
    2026-11-17); "On `future-covariates`, `predict` also accepts ..." (now on master).
    Checked.
17. **Stale line in `README.md`**: "ERCOT's own load forecast is not used as an input"
    (README:262, in "How leakage is prevented"). It is, as a known-ahead input, since
    2026-11-17. Checked.

## Done (move items here with date and commit)

- **ERCOT's forecasts in the live job**: `ridge_ercot` and `gbm_ercot` added 2026-11-17
  (6fdab17, backfill d9b05df on `live-data`); first run checked the same day.
- **Historical load-forecast vintages**: the Public Data API archive serves every hourly
  posting back past 2023; fetched for 2024-2025 on 2026-11-12 (fetcher 5413b5e, logbook
  c5f21cf).
