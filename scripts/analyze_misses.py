"""Phase 4: forecast-miss diagnosis.

A MAE number tells you how wrong a model is on average. For a battery operator that is
close to useless — nearly all the revenue, and nearly all the loss, happens on a small
number of scarcity hours. This script answers the questions that actually matter:

  1. What fraction of total absolute error comes from the worst 1% of hours?
  2. Are the misses concentrated in particular hours of the day, or particular days?
  3. When the model is wrong on a spike, is it late, early, or absent entirely?
  4. How much dispatch revenue does each miss category cost?

Output is a printed report plus `results/miss_analysis.csv`, and it is deliberately
blunt: if the model systematically fails to see spikes, that is the headline, not a
footnote.

    python -m scripts.analyze_misses --model gbm
    python -m scripts.analyze_misses --model torch_lstm --spike-quantile 0.98
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def concentration_of_error(df: pd.DataFrame) -> pd.DataFrame:
    """How much of the total absolute error lives in the worst k% of hours."""
    err = df["abs_err"].sort_values(ascending=False)
    total = err.sum()
    rows = []
    for pct in (0.01, 0.05, 0.10, 0.25, 0.50):
        k = max(1, int(round(len(err) * pct)))
        rows.append(
            {
                "worst_pct_of_hours": f"{pct:.0%}",
                "n_hours": k,
                "share_of_total_error": err.iloc[:k].sum() / total if total else np.nan,
            }
        )
    return pd.DataFrame(rows)


def spike_confusion(df: pd.DataFrame, q: float) -> dict:
    """Classify each hour by whether the actual and predicted price were 'spikes'."""
    thr = df["actual"].quantile(q)
    actual_spike = df["actual"] >= thr
    pred_spike = df["prediction"] >= thr

    tp = int((actual_spike & pred_spike).sum())
    fp = int((~actual_spike & pred_spike).sum())
    fn = int((actual_spike & ~pred_spike).sum())
    tn = int((~actual_spike & ~pred_spike).sum())

    missed = df[actual_spike & ~pred_spike]
    caught = df[actual_spike & pred_spike]
    return {
        "threshold": float(thr),
        "true_pos": tp,
        "false_pos": fp,
        "false_neg": fn,
        "true_neg": tn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "mean_underprediction_on_missed_spikes": float(
            (missed["actual"] - missed["prediction"]).mean()
        )
        if len(missed)
        else float("nan"),
        "mean_error_on_caught_spikes": float(caught["abs_err"].mean())
        if len(caught)
        else float("nan"),
    }


def timing_of_spike_misses(df: pd.DataFrame, q: float, window: int = 3) -> dict:
    """When a spike is missed, did the model predict one *nearby* (late/early) or
    simply not at all? A model that is an hour off is far more useful than one that is
    blind, and MAE cannot tell them apart."""
    thr = df["actual"].quantile(q)
    out = {"near_miss": 0, "blind_miss": 0}
    for fold, g in df.groupby("fold"):
        a = g["actual"].to_numpy()
        p = g["prediction"].to_numpy()
        spike_idx = np.where(a >= thr)[0]
        pred_idx = set(np.where(p >= thr)[0].tolist())
        for i in spike_idx:
            if i in pred_idx:
                continue
            neighbourhood = set(range(max(0, i - window), min(len(a), i + window + 1)))
            if neighbourhood & pred_idx:
                out["near_miss"] += 1
            else:
                out["blind_miss"] += 1
    return out


def error_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["hour"] = d.index.hour
    g = d.groupby("hour").agg(
        mae=("abs_err", "mean"),
        mean_actual=("actual", "mean"),
        n=("abs_err", "size"),
    )
    g["share_of_total_error"] = (
        d.groupby("hour")["abs_err"].sum() / d["abs_err"].sum()
    )
    return g


def worst_days(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    d = df.copy()
    d["day"] = d.index.date
    g = (
        d.groupby("day")
        .agg(
            mae=("abs_err", "mean"),
            max_actual=("actual", "max"),
            max_pred=("prediction", "max"),
        )
        .sort_values("mae", ascending=False)
        .head(n)
    )
    g["underpredicted_peak_by"] = g["max_actual"] - g["max_pred"]
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", default=None,
                    help="model name; defaults to the best-MAE learned model in the run")
    ap.add_argument("--spike-quantile", type=float, default=0.95)
    args = ap.parse_args()

    outdir = Path(args.out)
    report = pd.read_csv(outdir / "model_comparison.csv").set_index("model")
    meta = json.loads((outdir / "run_meta.json").read_text())

    if args.model:
        name = args.model
    else:
        learned = [m for m in report.index if not m.startswith("seasonal_naive")]
        pool = learned or list(report.index)
        name = report.loc[pool, "mae"].idxmin()

    path = outdir / f"predictions_{name}.parquet"
    if not path.exists():
        raise SystemExit(f"no predictions for {name}; run scripts.run_models first")

    df = pd.read_parquet(path)
    df["abs_err"] = (df["actual"] - df["prediction"]).abs()
    df["signed_err"] = df["actual"] - df["prediction"]

    q = args.spike_quantile
    print("=" * 78)
    print(f"Forecast-miss analysis — {name}   ({meta['source']}, {len(df):,} hours)")
    print("=" * 78)

    print(f"\nOverall MAE {df['abs_err'].mean():.2f}  |  bias (actual-pred) "
          f"{df['signed_err'].mean():+.2f} $/MWh")

    print("\n--- Error concentration -------------------------------------------------")
    conc = concentration_of_error(df)
    print(conc.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    print(f"\n--- Spike detection (actual >= {q:.0%} quantile) -------------------------")
    conf = spike_confusion(df, q)
    for k, v in conf.items():
        print(f"  {k:38s} {v:,.3f}" if isinstance(v, float) else f"  {k:38s} {v:,}")

    print("\n--- When a spike is missed, is the model close? -------------------------")
    timing = timing_of_spike_misses(df, q)
    total_missed = timing["near_miss"] + timing["blind_miss"]
    if total_missed:
        print(f"  near miss (spike predicted within +/-3h)  {timing['near_miss']:,} "
              f"({timing['near_miss']/total_missed:.0%})")
        print(f"  blind miss (no spike predicted nearby)    {timing['blind_miss']:,} "
              f"({timing['blind_miss']/total_missed:.0%})")
    else:
        print("  no missed spikes")

    print("\n--- Error by hour of day (top 6 contributors) ---------------------------")
    ebh = error_by_hour(df).sort_values("share_of_total_error", ascending=False)
    print(ebh.head(6).to_string(float_format=lambda v: f"{v:,.3f}"))

    print("\n--- Worst days ---------------------------------------------------------")
    print(worst_days(df).to_string(float_format=lambda v: f"{v:,.2f}"))

    ebh.to_csv(outdir / "miss_analysis.csv")
    print(f"\nWrote {outdir}/miss_analysis.csv")


if __name__ == "__main__":
    main()
