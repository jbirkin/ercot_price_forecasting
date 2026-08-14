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
import json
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


def build_factory(name: str, args) -> tuple:
    """Return (factory, note) for a model name. `note` records anything about the run
    that belongs in the results table (e.g. how often a DL model was refit)."""
    horizon = args.horizon

    if name == "seasonal_naive_24h":
        return (lambda: SeasonalNaive(season=24), "")
    if name == "seasonal_naive_168h":
        return (lambda: SeasonalNaive(season=168), "")
    if name == "ridge":
        return (lambda: LinearRegressionForecaster(), "refit every origin")
    if name == "gbm":
        return (
            lambda: GBMForecaster(max_iter=args.gbm_iter),
            "refit every origin",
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
                ),
                refit_every=args.refit_every,
                horizon=horizon,
            ),
            f"refit every {args.refit_every} origins",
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
                ),
                refit_every=args.refit_every,
                horizon=horizon,
            ),
            f"refit every {args.refit_every} origins",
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
    ap.add_argument("--periods", type=int, default=24 * 365,
                    help="hours of synthetic data to generate")
    ap.add_argument("--quick", action="store_true",
                    help="small span + short training, for a smoke test")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--data", default="data/ercot.parquet")
    ap.add_argument("--out", default="results")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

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

    rows = []
    predictions = {}
    for name in args.models:
        factory, note = build_factory(name, args)
        t0 = time.perf_counter()
        try:
            result = walk_forward(
                df,
                forecaster_factory=factory,
                train_days=args.train_days,
                horizon=args.horizon,
                step=args.step,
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
    for name, res in predictions.items():
        res.to_parquet(outdir / f"predictions_{name}.parquet")
    meta = {
        "source": source,
        "train_days": args.train_days,
        "horizon": args.horizon,
        "step": args.step,
        "lookback": args.lookback,
        "refit_every": args.refit_every,
        "epochs": args.epochs,
        "n_folds": int(n_folds),
        "models": list(predictions.keys()),
    }
    (outdir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nWrote {outdir}/model_comparison.csv, per-model predictions, and run_meta.json")


if __name__ == "__main__":
    main()
