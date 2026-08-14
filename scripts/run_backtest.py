"""Run the seasonal-naive baselines under the walk-forward backtest.

Defaults to synthetic data so it runs with no network. Pass --real to use cached
ERCOT data instead (see scripts/pull_data.py).

    python -m scripts.run_backtest
    python -m scripts.run_backtest --train-days 90 --season 168
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.backtest import walk_forward
from src.baselines import SeasonalNaive
from src.data import make_synthetic_prices
from src.metrics import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-days", type=int, default=60)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--seasons", type=int, nargs="+", default=[24, 168])
    ap.add_argument("--data", default="data/ercot.parquet",
                    help="parquet to use with --real")
    ap.add_argument("--real", action="store_true",
                    help="use cached real ERCOT data instead of synthetic")
    args = ap.parse_args()

    if args.real:
        df = pd.read_parquet(args.data)
        print(f"Loaded real data: {df.shape[0]} rows {df.index.min()}..{df.index.max()}")
    else:
        df = make_synthetic_prices()
        print(f"Synthetic data: {df.shape[0]} rows {df.index.min()}..{df.index.max()}")

    rows = []
    for season in args.seasons:
        result = walk_forward(
            df,
            forecaster_factory=lambda s=season: SeasonalNaive(season=s),
            train_days=args.train_days,
            horizon=args.horizon,
        )
        m = summarize(result)
        m["model"] = f"seasonal_naive_{season}h"
        rows.append(m)

    report = pd.DataFrame(rows).set_index("model")
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    print("\nBacktest summary (lower MAE/RMSE better; capture_ratio closer to 1 better):\n")
    print(report.to_string())


if __name__ == "__main__":
    main()
