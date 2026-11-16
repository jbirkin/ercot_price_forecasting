"""Phase 2-3: run every forecaster under the same walk-forward backtest and compare.

Ladder of models, cheapest first:

    seasonal_naive_24h   same hour yesterday          (Phase 1 baseline)
    seasonal_naive_168h  same hour last week          (Phase 1 baseline)
    ridge                calendar + lag features      (linear sanity check)
    gbm                  HistGradientBoosting         (Phase 2)
    torch_lstm           PyTorch seq2seq LSTM         (Phase 3a)
    tf_tcn               TF dilated causal TCN        (Phase 3b)

Every model sees identical folds, identical horizon, and identical training windows.
The comparison is the deliverable — a deep model that loses to gradient boosting is a
legitimate result and gets reported as one.

    python -m scripts.run_models --quick          # fast smoke run, small span
    python -m scripts.run_models                  # full run on synthetic data
    python -m scripts.run_models --real           # cached ERCOT data
    python -m scripts.run_models --models gbm torch_lstm
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import walk_forward
from src.baselines import SeasonalNaive
from src.data import make_synthetic_prices
from src.gbm import GBMForecaster, LinearRegressionForecaster
from src.metrics import summarize
from src.refit import PeriodicRefit

ALL_MODELS = [
    "seasonal_naive_24h",
    "seasonal_naive_168h",
    "ridge",
    "gbm",
    "torch_lstm",
    "tf_tcn",
]


def _git_commit() -> str | None:
    """The commit this run's code came from, so a saved run can be traced back.

    Returns None when git is unavailable (a deployed container, a downloaded copy)
    rather than failing a multi-hour run over provenance metadata. A dirty tree is
    marked `<sha>-dirty`: recording a bare hash while uncommitted edits were in play
    would assert a reproducibility that does not hold, which is worse than recording
    nothing at all.
    """
    import subprocess

    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return None


def acquire_lock(outdir: Path) -> None:
    """Refuse to start if another run is already writing to `outdir`.

    A full run is hours long and prints nothing for most of it, so a run that looks
    dead is usually just buffering. On 2026-08-13 that led to two copies running
    concurrently for 90 minutes, fighting over the same output files. Cheaper to
    make the second one refuse to start.
    """
    lock = outdir / ".run_models.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().split()[0])
        except (ValueError, IndexError):
            pid = None
        alive = False
        if pid is not None:
            try:
                os.kill(pid, 0)          # signal 0 tests existence, does not kill
                alive = True
            except ProcessLookupError:
                alive = False            # no such process — stale lock
            except PermissionError:
                alive = True             # exists, owned by someone else
        if alive:
            sys.exit(
                f"Another run is active (pid {pid}, lock {lock}).\n"
                f"If you are sure it is dead, delete the lock and rerun."
            )
        print(f"Clearing stale lock from pid {pid} (no such process).")
        lock.unlink(missing_ok=True)
    lock.write_text(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    atexit.register(lambda: lock.unlink(missing_ok=True))


def checkpoint(rows: list, outdir: Path) -> None:
    """Write the comparison table as it stands, after every model.

    The previous version wrote results only once every model had finished, so a run
    that died at hour two left nothing behind — including for the models that had
    already succeeded.
    """
    if not rows:
        return
    pd.DataFrame(rows).set_index("model").to_csv(outdir / "model_comparison_partial.csv")


def build_factory(name: str, args) -> tuple:
    """Return (factory, note) for a model name. `note` records anything about the run
    that belongs in the results table (e.g. how often a DL model was refit)."""
    horizon = args.horizon

    if name == "seasonal_naive_24h":
        return (lambda: SeasonalNaive(season=24), "")
    if name == "seasonal_naive_168h":
        return (lambda: SeasonalNaive(season=168), "")
    future_exog = tuple(args.future_exog)
    future_note = f", future_exog={future_exog}" if future_exog else ""
    if name == "ridge":
        return (
            lambda: LinearRegressionForecaster(future_exog=future_exog),
            f"refit every origin{future_note}",
        )
    if name == "gbm":
        return (
            lambda: GBMForecaster(max_iter=args.gbm_iter, future_exog=future_exog),
            f"refit every origin{future_note}",
        )
    exog = tuple(args.exog)
    exog_note = f", exog={exog}" if exog else ""
    spike_note = f", spike_alpha={args.spike_alpha}" if args.spike_alpha else ""
    seed_note = f", seed={args.seed}" if args.seed else ""
    cal_note = (
        f", future_calendar={args.future_calendar}"
        if args.future_calendar != "full"
        else ""
    )
    if name == "torch_lstm":
        from src.torch_lstm import TorchLSTMForecaster

        return (
            PeriodicRefit.factory(
                lambda: TorchLSTMForecaster(
                    lookback=args.lookback,
                    epochs=args.epochs,
                    hidden=args.hidden,
                    verbose=args.verbose,
                    exog=exog,
                    future_exog=future_exog,
                    future_calendar=args.future_calendar,
                    spike_alpha=args.spike_alpha,
                    seed=args.seed,
                ),
                refit_every=args.refit_every,
                horizon=horizon,
            ),
            f"refit every {args.refit_every} origins{exog_note}{future_note}{cal_note}{spike_note}{seed_note}",
        )
    if name == "tf_tcn":
        from src.tf_tcn import TFTemporalCNNForecaster

        return (
            PeriodicRefit.factory(
                lambda: TFTemporalCNNForecaster(
                    lookback=args.lookback,
                    epochs=args.epochs,
                    filters=args.filters,
                    verbose=args.verbose,
                    exog=exog,
                ),
                refit_every=args.refit_every,
                horizon=horizon,
            ),
            f"refit every {args.refit_every} origins{exog_note}",
        )
    raise ValueError(f"unknown model: {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--train-days", type=int, default=90)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--step", type=int, default=24)
    ap.add_argument("--lookback", type=int, default=168)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--filters", type=int, default=48)
    ap.add_argument("--gbm-iter", type=int, default=300)
    ap.add_argument("--refit-every", type=int, default=14,
                    help="how many origins a neural model is reused for (see src/refit.py)")
    ap.add_argument("--future-calendar", choices=["full", "compact"], default="full",
                    help="torch_lstm only: per-hour horizon calendar, or a per-window summary")
    ap.add_argument("--future-exog", nargs="*", default=[],
                    help="known-ahead columns fed over the horizon, e.g. --future-exog temp_c_fc")
    ap.add_argument("--exog", nargs="*", default=[],
                    help="extra past-value columns to feed the DL models, e.g. --exog load")
    ap.add_argument("--spike-alpha", type=float, default=0.0,
                    help="torch_lstm only: weight for spike-weighted MSE (see src/torch_lstm.py)")
    ap.add_argument("--seed", type=int, default=0,
                    help="torch_lstm only: RNG seed, for measuring run-to-run spread")
    ap.add_argument("--periods", type=int, default=24 * 365,
                    help="hours of synthetic data to generate")
    ap.add_argument("--quick", action="store_true",
                    help="small span + short training, for a smoke test")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--data", default="data/ercot.parquet")
    ap.add_argument("--out", default="results")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    # A multi-hour run that buffers its output looks identical to a hung one. Line
    # buffering costs nothing here and makes progress visible through a tail -f.
    sys.stdout.reconfigure(line_buffering=True)

    if args.quick:
        args.periods = 24 * 150
        args.train_days = 60
        args.epochs = 12
        args.refit_every = 30
        args.gbm_iter = 120

    if args.real:
        df = pd.read_parquet(args.data)
        source = f"real ERCOT ({args.data})"
    else:
        df = make_synthetic_prices(periods=args.periods)
        source = "synthetic"

    print(f"Data: {source} — {len(df):,} hours, {df.index.min()} .. {df.index.max()}")
    print(f"Walk-forward: train_days={args.train_days} horizon={args.horizon} step={args.step}")
    n_folds = max(0, (len(df) - args.train_days * 24 - args.horizon) // args.step + 1)
    print(f"Folds per model: ~{n_folds}\n")

    outdir = Path(args.out)
    outdir.mkdir(exist_ok=True)
    acquire_lock(outdir)

    rows = []
    predictions = {}
    for name in args.models:
        factory, note = build_factory(name, args)
        print(f"  {name:20s} started {time.strftime('%H:%M:%S')} ...")
        t0 = time.perf_counter()
        try:
            result = walk_forward(
                df,
                forecaster_factory=factory,
                train_days=args.train_days,
                horizon=args.horizon,
                step=args.step,
                # Only the deep models read these; the classical ones ignore the
                # kwarg entirely because walk_forward omits it when empty.
                known_future_cols=tuple(args.future_exog),
            )
        except Exception as exc:  # a failing model shouldn't kill the whole comparison
            print(f"  {name:20s} FAILED: {type(exc).__name__}: {exc}")
            continue
        elapsed = time.perf_counter() - t0

        m = summarize(result)
        m["model"] = name
        m["fit_seconds"] = round(elapsed, 1)
        m["note"] = note
        rows.append(m)
        predictions[name] = result

        print(
            f"  {name:20s} MAE {m['mae']:8.3f}  RMSE {m['rmse']:8.3f}  "
            f"capture {m.get('dispatch_capture_ratio', float('nan')):.3f}  ({elapsed:.1f}s)"
        )

        # Persist as we go: a model that took 57 minutes should survive a crash in the
        # one that runs after it.
        checkpoint(rows, outdir)
        result.to_parquet(outdir / f"predictions_{name}.parquet")

    if not rows:
        print("\nNo model completed successfully.")
        return

    report = pd.DataFrame(rows).set_index("model")

    # Skill relative to the strongest seasonal-naive baseline: the number that decides
    # whether any of this was worth building.
    naive_cols = [c for c in report.index if c.startswith("seasonal_naive")]
    if naive_cols:
        best_naive_mae = report.loc[naive_cols, "mae"].min()
        report["mae_skill_vs_naive"] = 1.0 - report["mae"] / best_naive_mae

    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    pd.set_option("display.width", 200)
    print("\n" + "=" * 100)
    print("Backtest summary — lower MAE/RMSE better; capture_ratio and skill closer to 1 better")
    print("=" * 100)
    print(report.to_string())

    report.to_csv(outdir / "model_comparison.csv")
    (outdir / "model_comparison_partial.csv").unlink(missing_ok=True)  # superseded
    for name, res in predictions.items():
        res.to_parquet(outdir / f"predictions_{name}.parquet")
    meta = {
        "source": source,
        "git_commit": _git_commit(),
        "train_days": args.train_days,
        "horizon": args.horizon,
        "step": args.step,
        "lookback": args.lookback,
        "refit_every": args.refit_every,
        "epochs": args.epochs,
        "seed": args.seed,
        "future_exog": list(args.future_exog),
        "future_calendar": args.future_calendar,
        "n_folds": int(n_folds),
        "models": list(predictions.keys()),
    }
    (outdir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nWrote {outdir}/model_comparison.csv, per-model predictions, and run_meta.json")


if __name__ == "__main__":
    main()
