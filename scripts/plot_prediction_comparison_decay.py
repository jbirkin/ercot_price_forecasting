"""Actual vs. predicted, same two folds as plot_prediction_comparison.py, with a
weight_decay=1e-4 LSTM variant added alongside the original.

    python -m scripts.plot_prediction_comparison_decay

Doesn't touch results/prediction_comparison.png — writes a separate file so the
original stays intact for comparison. Colors for actual/naive/LSTM/TCN are identical
to the original plot; "LSTM (decay)" is new, using categorical slot 4 (yellow),
which the dataviz skill's default order validates as safe adjacent to slot 2 (orange)
and slot 3 (aqua) specifically for line charts (the "adjacent" pairlist, not the
stricter "all-pairs" one that scatter/small-multiples need).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = {
    "seasonal_naive_24h": ("naive (yesterday)", "#2a78d6"),
    "torch_lstm":         ("LSTM",              "#eb6834"),
    "tf_tcn":              ("temporal CNN",      "#1baf7a"),
}
DECAY_COLOR = "#eda100"
ACTUAL_COLOR = "#1a1a19"


def load_fold(outdir: Path, fold: int) -> dict[str, pd.DataFrame]:
    out = {}
    for name in MODELS:
        df = pd.read_parquet(outdir / f"predictions_{name}.parquet")
        out[name] = df[df.fold == fold]
    return out


def plot_panel(ax, data, decay_pred, title):
    any_df = next(iter(data.values()))
    hours = range(len(any_df))
    ax.plot(hours, any_df["actual"].to_numpy(), color=ACTUAL_COLOR, lw=2.5,
            label="actual", zorder=5, solid_capstyle="round")
    for name, (label, color) in MODELS.items():
        ax.plot(hours, data[name]["prediction"].to_numpy(), color=color, lw=1.8,
                label=label, alpha=0.95, solid_capstyle="round")
    ax.plot(hours, decay_pred, color=DECAY_COLOR, lw=1.8, label="LSTM (weight_decay=1e-4)",
            alpha=0.95, solid_capstyle="round", linestyle=(0, (5, 1)))

    ax.set_xlim(0, len(any_df) - 1)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("$/MWh")
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    outdir = Path("results")
    scratch = Path("/tmp/claude-1000/-home-jack-Documents-career/5eee78c0-d81a-4afa-a7f2-56c6fd178b43/scratchpad")
    pred38_decay = np.load(scratch / "pred38_decay.npy")
    pred156_decay = np.load(scratch / "pred156_decay.npy")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    spike = load_fold(outdir, fold=38)
    calm = load_fold(outdir, fold=156)

    plot_panel(axes[0], spike, pred38_decay,
               "Worst spike in the dataset (fold 38) — actual peak $2,215")
    plot_panel(axes[1], calm, pred156_decay,
               "Actual is calm (fold 156) — does weight decay help?")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.1),
               ncol=3, frameon=False, fontsize=9.5)

    fig.suptitle("Same two days, with the regularized LSTM added (dashed)",
                 fontsize=13, fontweight="bold", y=1.22)
    fig.tight_layout()
    out_path = outdir / "prediction_comparison_weight_decay.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
