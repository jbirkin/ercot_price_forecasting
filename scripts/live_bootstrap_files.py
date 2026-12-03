"""Turn scored live forecasts into the files scripts/bootstrap_compare.py reads.

Writes one parquet per live model (hourly `actual` and `prediction`, every scored day
since --start) and prints each model's totals next to scores.csv's, which must match.

    python -m scripts.live_bootstrap_files --start 2026-11-18 --out results/experiments/live_14d
    python -m scripts.bootstrap_compare OUT/ridge_ercot.parquet OUT/gbm_ercot.parquet --block 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.metrics import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default="live-data")
    ap.add_argument("--start", required=True, help="first scored day, YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="last scored day (default: latest)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    live, out = Path(args.live), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(live / "scores.csv")
    scores = scores[scores.day >= args.start]
    if args.end:
        scores = scores[scores.day <= args.end]
    days = sorted(scores.day.unique())

    actual = pd.read_csv(live / "actuals.csv", index_col=0)["price"]
    actual.index = pd.to_datetime(actual.index, utc=True)
    fc = pd.concat(pd.read_csv(live / "forecasts" / f"{d}.csv") for d in days)
    fc["timestamp"] = pd.to_datetime(fc["timestamp"], utc=True)
    print(f"{len(days)} days: {days[0]} .. {days[-1]}")

    rows = []
    for model, g in fc.groupby("model"):
        g = g.set_index("timestamp").sort_index()
        frame = pd.DataFrame(
            {"actual": actual.reindex(g.index), "prediction": g["prediction"]}
        )
        if len(frame) != 24 * len(days) or frame.isna().any().any():
            raise ValueError(f"{model}: missing hours or actuals")
        frame.to_parquet(out / f"{model}.parquet")
        s, sc = summarize(frame), scores[scores.model == model]
        rows.append({
            "model": model,
            "mae": s["mae"], "mae_scores_csv": sc["mae"].mean(),
            "revenue": s["dispatch_realized"], "revenue_scores_csv": sc["revenue"].sum(),
            "capture_ratio": s["dispatch_capture_ratio"],
        })
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
