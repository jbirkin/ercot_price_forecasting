"""Score past live forecasts against the prices ERCOT has since published.

Each daily run writes one forecast file named for the day it predicts. That day's real
prices only exist afterwards, so a forecast is scored on a later run: this script finds
every forecast file whose hours are all covered by actual prices and not yet scored,
and appends one row per model to scores.csv (see src.metrics.score_day).

It also writes the recent actual prices to actuals.csv, so the dashboard can draw
forecast against actual without needing ERCOT credentials of its own.

    python -m scripts.score_forecasts --forecasts live-data/forecasts --out live-data
"""
from __future__ import annotations

import argparse
import pathlib

import pandas as pd

from src.metrics import score_day


def _read_forecast(path: pathlib.Path) -> pd.DataFrame:
    """One forecast file as a table: UTC timestamp index, one column per model."""
    raw = pd.read_csv(path)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    return raw.pivot(index="timestamp", columns="model", values="prediction").sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecasts", default="live-data/forecasts")
    ap.add_argument("--data", default="data/live.parquet")
    ap.add_argument("--out", default="live-data")
    ap.add_argument("--actual-days", type=int, default=30,
                    help="days of actual prices to publish for the dashboard")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    actual = pd.read_parquet(args.data)["price"]
    actual.index = actual.index.tz_convert("UTC")

    # Scores already written are kept as they are. The data file only holds ~100 days,
    # so rebuilding from scratch would silently drop every older day.
    scores_path = out / "scores.csv"
    if scores_path.exists():
        scores = pd.read_csv(scores_path, dtype={"day": str})
    else:
        scores = pd.DataFrame(columns=["day", "model", "mae", "revenue", "best_revenue"])
    done = set(scores["day"])

    new_rows, pending = [], []
    for path in sorted(pathlib.Path(args.forecasts).glob("*.csv")):
        day = path.stem
        if day in done:
            continue
        forecast = _read_forecast(path)
        # Not scorable until every forecast hour has a published price.
        if not forecast.index.isin(actual.index).all():
            pending.append(day)
            continue
        prices = actual.loc[forecast.index].to_numpy()
        for model in forecast.columns:
            row = score_day(prices, forecast[model].to_numpy())
            new_rows.append({"day": day, "model": model, **row})

    if new_rows:
        # An empty frame in a concat is deprecated, so leave it out on the first run.
        parts = [f for f in (scores, pd.DataFrame(new_rows)) if not f.empty]
        scores = pd.concat(parts, ignore_index=True)
    scores = scores.sort_values(["day", "model"]).reset_index(drop=True)
    scores.to_csv(scores_path, index=False, float_format="%.4f")

    recent = actual[actual.index >= actual.index[-1] - pd.Timedelta(days=args.actual_days)]
    recent.index = recent.index.tz_convert("US/Central")
    recent.rename_axis("timestamp").to_frame("price").to_csv(out / "actuals.csv")

    print(f"newly scored: {sorted({r['day'] for r in new_rows}) or 'none'}")
    print(f"awaiting prices: {pending or 'none'}")
    print(f"scores.csv: {len(scores)} rows over {scores['day'].nunique()} days")
    print(f"actuals.csv: {len(recent)} hours, {recent.index[0]} .. {recent.index[-1]}")


if __name__ == "__main__":
    main()
