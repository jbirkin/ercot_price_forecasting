"""Actual vs. predicted for the 10 folds where spike-weighted MSE (alpha=0.05) helped
the LSTM most, and the 10 where it hurt most, out of the full 640-fold real-data
comparison. Same structure as plot_load_fold_extremes.py, for the spike-weighting
experiment instead of the load-channel one.

    python -m scripts.plot_spike_weight_fold_extremes

Reads results/predictions_torch_lstm.parquet (baseline, alpha=0, the original real
run) and results/experiments/spike_alpha05/predictions_torch_lstm.parquet (alpha=0.05, same 640
folds, same refit_every=14) — both already on disk.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ACTUAL_COLOR = "#1a1a19"
BASELINE_COLOR = "#eb6834"
SPIKE_COLOR = "#4a3aa7"  # matches "alpha=0.05" from plot_spike_weight_comparison.py


def per_fold_mae(df: pd.DataFrame) -> pd.Series:
    return df.assign(abs_err=(df.actual - df.prediction).abs()).groupby("fold")["abs_err"].mean()


def plot_panel(ax, base_fold: pd.DataFrame, spike_fold: pd.DataFrame, fold: int, improvement: float) -> None:
    hours = range(len(base_fold))
    ax.plot(hours, base_fold["actual"].to_numpy(), color=ACTUAL_COLOR, lw=2.2,
             label="actual", zorder=5, solid_capstyle="round")
    ax.plot(hours, base_fold["prediction"].to_numpy(), color=BASELINE_COLOR, lw=1.6,
             label="LSTM (plain MSE)", alpha=0.95, solid_capstyle="round")
    ax.plot(hours, spike_fold["prediction"].to_numpy(), color=SPIKE_COLOR, lw=1.6,
             label="LSTM (spike-weighted, alpha=0.05)", alpha=0.95, solid_capstyle="round")

    sign = "+" if improvement >= 0 else "-"
    ax.set_title(f"fold {fold}  ({sign}${abs(improvement):.1f} MAE)", fontsize=9.5, loc="left")
    ax.set_xlim(0, len(base_fold) - 1)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def make_grid(cmp: pd.DataFrame, folds: list, base: pd.DataFrame, spike: pd.DataFrame, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(19, 6.5), sharey=False)
    for ax, fold in zip(axes.ravel(), folds):
        plot_panel(
            ax,
            base[base.fold == fold],
            spike[spike.fold == fold],
            fold,
            cmp.loc[fold, "improvement"],
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3,
               frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")


def main() -> None:
    base = pd.read_parquet("results/predictions_torch_lstm.parquet")
    spike = pd.read_parquet("results/experiments/spike_alpha05/predictions_torch_lstm.parquet")

    mae_base = per_fold_mae(base)
    mae_spike = per_fold_mae(spike)
    cmp = pd.DataFrame({"mae_base": mae_base, "mae_spike": mae_spike})
    cmp["improvement"] = cmp.mae_base - cmp.mae_spike
    cmp = cmp.sort_values("improvement", ascending=False)

    outdir = Path("results/experiments/spike_alpha05")
    best = cmp.head(10).index.tolist()
    worst = cmp.tail(10).index.tolist()[::-1]

    make_grid(cmp, best, base, spike, "10 folds where spike-weighted MSE helped most", outdir / "best_folds.png")
    make_grid(cmp, worst, base, spike, "10 folds where spike-weighted MSE hurt most", outdir / "worst_folds.png")

    cmp.to_csv(outdir / "fold_comparison.csv")
    print(f"wrote {outdir / 'fold_comparison.csv'}")
    print(f"folds helped: {(cmp.improvement > 0).sum()} / {len(cmp)}")
    print(f"mean improvement: {cmp.improvement.mean():.3f}   median: {cmp.improvement.median():.3f}")


if __name__ == "__main__":
    main()
