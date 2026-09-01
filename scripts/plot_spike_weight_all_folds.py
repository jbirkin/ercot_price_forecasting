"""The full-distribution view of the spike-weighted MSE experiment: all 640 folds at
once, not just the curated best/worst 10 (see plot_spike_weight_fold_extremes.py for
those). Two panels:

  1. Histogram of per-fold improvement (baseline MAE - weighted MAE). A model that
     helped roughly as often as it hurt would center near zero and look symmetric;
     this shows whether it does.
  2. Scatter of baseline MAE vs. weighted MAE, one point per fold, with a y=x
     reference line. Points above the line are folds where spike-weighting made
     things worse; below, better. This also shows *where* the damage concentrates
     (small-MAE calm folds vs. large-MAE spike folds).

    python -m scripts.plot_spike_weight_all_folds
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASELINE_COLOR = "#eb6834"
SPIKE_COLOR = "#4a3aa7"
HELPED_COLOR = "#008300"
HURT_COLOR = "#d03b3b"


def per_fold_mae(df: pd.DataFrame) -> pd.Series:
    return df.assign(abs_err=(df.actual - df.prediction).abs()).groupby("fold")["abs_err"].mean()


def main() -> None:
    base = pd.read_parquet("results/predictions_torch_lstm.parquet")
    spike = pd.read_parquet("results/experiments/spike_alpha05/predictions_torch_lstm.parquet")

    cmp = pd.DataFrame({"mae_base": per_fold_mae(base), "mae_spike": per_fold_mae(spike)})
    cmp["improvement"] = cmp.mae_base - cmp.mae_spike
    n = len(cmp)
    n_helped = int((cmp.improvement > 0).sum())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.hist(cmp["improvement"], bins=60, color=SPIKE_COLOR, alpha=0.85)
    ax.axvline(0, color="#1a1a19", lw=1.2, linestyle="--")
    ax.set_xlabel("improvement ($ MAE, baseline - weighted)")
    ax.set_ylabel("number of folds")
    ax.set_title(
        f"Per-fold improvement, all {n} folds\n"
        f"helped: {n_helped} ({n_helped/n:.0%})   hurt: {n - n_helped} ({(n - n_helped)/n:.0%})   "
        f"mean: {cmp['improvement'].mean():+.2f}",
        fontsize=10.5, loc="left",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    ax2 = axes[1]
    colors = [HELPED_COLOR if v > 0 else HURT_COLOR for v in cmp["improvement"]]
    ax2.scatter(cmp["mae_base"], cmp["mae_spike"], c=colors, s=14, alpha=0.6, linewidths=0)
    lim = max(cmp["mae_base"].max(), cmp["mae_spike"].max()) * 1.05
    ax2.plot([0, lim], [0, lim], color="#1a1a19", lw=1, linestyle="--", label="y = x (no change)")
    ax2.set_xlim(0, lim)
    ax2.set_ylim(0, lim)
    ax2.set_xlabel("baseline (plain MSE) fold MAE")
    ax2.set_ylabel("spike-weighted (alpha=0.05) fold MAE")
    ax2.set_title("Per-fold MAE, baseline vs. weighted\n(above the line = weighting made it worse)",
                   fontsize=10.5, loc="left")
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    ax2.grid(alpha=0.2)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Spike-weighted MSE vs. plain MSE — every fold, not just the extremes",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    out_path = Path("results/experiments/spike_alpha05") / "all_folds_summary.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
