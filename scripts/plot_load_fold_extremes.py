"""Actual vs. predicted for the 10 folds where adding a load channel helped the LSTM
most, and the 10 where it hurt most, out of the 640-fold real-data comparison.

    python -m scripts.plot_load_fold_extremes

Per-fold improvement is `mae_base - mae_load` (positive = load helped that fold).
Reads results/predictions_torch_lstm.parquet (no load, the original real run) and
results/experiments/load_90d/predictions_torch_lstm.parquet (exog=("load",), same 640 folds,
same refit_every=14) — both already on disk, nothing is retrained here.

Colors: `actual` gets the dark reference line (not a competing series). The two LSTM
variants use categorical slots 2 (orange, no-load — matches its color in every other
plot in this project) and 5 (magenta, +load) from the dataviz skill's palette, chosen
over slot 3/4 (aqua/yellow) because those are already claimed by TCN and the
weight-decay variant elsewhere in this project's plots — reusing them here would imply
a relationship between unrelated experiments.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ACTUAL_COLOR = "#1a1a19"
NO_LOAD_COLOR = "#eb6834"
LOAD_COLOR = "#e87ba4"


def per_fold_mae(df: pd.DataFrame) -> pd.Series:
    return df.assign(abs_err=(df.actual - df.prediction).abs()).groupby("fold")["abs_err"].mean()


def plot_panel(ax, base_fold: pd.DataFrame, load_fold: pd.DataFrame, fold: int, improvement: float) -> None:
    hours = range(len(base_fold))
    ax.plot(hours, base_fold["actual"].to_numpy(), color=ACTUAL_COLOR, lw=2.2,
             label="actual", zorder=5, solid_capstyle="round")
    ax.plot(hours, base_fold["prediction"].to_numpy(), color=NO_LOAD_COLOR, lw=1.6,
             label="LSTM (no load)", alpha=0.95, solid_capstyle="round")
    ax.plot(hours, load_fold["prediction"].to_numpy(), color=LOAD_COLOR, lw=1.6,
             label="LSTM (+load)", alpha=0.95, solid_capstyle="round")

    sign = "+" if improvement >= 0 else "-"
    ax.set_title(f"fold {fold}  ({sign}${abs(improvement):.1f} MAE)", fontsize=9.5, loc="left")
    ax.set_xlim(0, len(base_fold) - 1)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def make_grid(cmp: pd.DataFrame, folds: list, base: pd.DataFrame, load: pd.DataFrame, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(19, 6.5), sharey=False)
    for ax, fold in zip(axes.ravel(), folds):
        plot_panel(
            ax,
            base[base.fold == fold],
            load[load.fold == fold],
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
    load = pd.read_parquet("results/experiments/load_90d/predictions_torch_lstm.parquet")

    mae_base = per_fold_mae(base)
    mae_load = per_fold_mae(load)
    cmp = pd.DataFrame({"mae_base": mae_base, "mae_load": mae_load})
    cmp["improvement"] = cmp.mae_base - cmp.mae_load
    cmp = cmp.sort_values("improvement", ascending=False)

    outdir = Path("results/experiments/load_90d")
    best = cmp.head(10).index.tolist()
    worst = cmp.tail(10).index.tolist()[::-1]  # worst-first, left to right

    make_grid(cmp, best, base, load, "10 folds where +load helped most", outdir / "best_folds.png")
    make_grid(cmp, worst, base, load, "10 folds where +load hurt most", outdir / "worst_folds.png")

    cmp.to_csv(outdir / "fold_comparison.csv")
    print(f"wrote {outdir / 'fold_comparison.csv'}")


if __name__ == "__main__":
    main()
