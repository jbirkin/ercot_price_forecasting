"""Produce the figures that go in the README.

Three plots, each answering a question a reviewer would actually ask:

  1. error_by_model.png    — how do the models compare on MAE/RMSE, and does any of
                             them beat seasonal-naive?
  2. forecast_examples.png — what does a good day and a bad day look like? (a table of
                             MAEs hides the fact that everything fails on spike days)
  3. error_by_hour.png     — where in the 24h curve does the error live? Evening peak
                             errors cost battery revenue; overnight errors mostly don't.

    python -m scripts.plot_results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_results(outdir: Path) -> tuple[pd.DataFrame, dict, dict]:
    report = pd.read_csv(outdir / "model_comparison.csv").set_index("model")
    meta = json.loads((outdir / "run_meta.json").read_text())
    preds = {}
    for name in meta["models"]:
        f = outdir / f"predictions_{name}.parquet"
        if f.exists():
            preds[name] = pd.read_parquet(f)
    return report, meta, preds


def plot_error_by_model(report: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = report.sort_values("mae").index

    for ax, metric, label in zip(axes, ["mae", "rmse"], ["MAE ($/MWh)", "RMSE ($/MWh)"]):
        vals = report.loc[order, metric]
        colors = ["#9aa0a6" if m.startswith("seasonal_naive") else "#1a73e8" for m in order]
        ax.barh(range(len(order)), vals, color=colors)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.3)

        # Baseline reference line — the bar that everything must clear.
        naive = [m for m in report.index if m.startswith("seasonal_naive")]
        if naive:
            best = report.loc[naive, metric].min()
            ax.axvline(best, color="#d93025", ls="--", lw=1.2)
            ax.text(best, len(order) - 0.4, "  best naive", color="#d93025", fontsize=8, va="top")

    fig.suptitle("Forecast error by model (grey = baseline, blue = learned)", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "error_by_model.png", dpi=140)
    plt.close(fig)


def plot_forecast_examples(preds: dict, outdir: Path, n_days: int = 3) -> None:
    """Show the best and worst forecast days for the lowest-MAE learned model."""
    if not preds:
        return
    # Pick a non-baseline model if one exists.
    learned = [k for k in preds if not k.startswith("seasonal_naive")]
    name = learned[0] if learned else list(preds)[0]
    df = preds[name].copy()
    df["abs_err"] = (df["actual"] - df["prediction"]).abs()
    by_fold = df.groupby("fold")["abs_err"].mean().sort_values()

    picks = list(by_fold.index[:n_days]) + list(by_fold.index[-n_days:])
    titles = [f"best #{i+1}" for i in range(n_days)] + [f"worst #{i+1}" for i in range(n_days)]

    fig, axes = plt.subplots(2, n_days, figsize=(4.2 * n_days, 6.5), sharex=True)
    axes = np.atleast_2d(axes)
    for ax, fold, title in zip(axes.ravel(), picks, titles):
        g = df[df["fold"] == fold]
        ax.plot(range(len(g)), g["actual"].to_numpy(), label="actual", color="#202124", lw=1.6)
        ax.plot(range(len(g)), g["prediction"].to_numpy(), label="forecast", color="#1a73e8", lw=1.4, ls="--")
        ax.set_title(f"{title} (MAE {g['abs_err'].mean():.1f})", fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_xlabel("hour of day")
    axes[0, 0].set_ylabel("$/MWh")
    axes[1, 0].set_ylabel("$/MWh")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{name}: best and worst forecast days", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "forecast_examples.png", dpi=140)
    plt.close(fig)


def plot_error_by_hour(preds: dict, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, df in preds.items():
        d = df.copy()
        d["hour"] = d.index.hour
        d["abs_err"] = (d["actual"] - d["prediction"]).abs()
        curve = d.groupby("hour")["abs_err"].mean()
        style = dict(lw=1.2, ls="--", color="#9aa0a6") if name.startswith("seasonal_naive") else dict(lw=1.8)
        ax.plot(curve.index, curve.to_numpy(), label=name, **style)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("mean absolute error ($/MWh)")
    ax.set_title("Where the error lives across the 24h curve", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(outdir / "error_by_hour.png", dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    outdir = Path(args.out)

    report, meta, preds = load_results(outdir)
    plot_error_by_model(report, outdir)
    plot_forecast_examples(preds, outdir)
    plot_error_by_hour(preds, outdir)
    print(f"Wrote figures to {outdir}/: error_by_model.png, forecast_examples.png, error_by_hour.png")


if __name__ == "__main__":
    main()
