"""Actual vs. predicted on the two canonical folds (38 = worst spike, 156 = calmest
day), comparing plain MSE against spike-weighted MSE at two alpha values.

    python -m scripts.plot_spike_weight_comparison

Reads the baseline (alpha=0) from results/predictions_torch_lstm.parquet and the two
weighted variants from the .npy files scripts/spike_weight_quick_test.py writes to
scratch. Colors: actual stays the dark reference line; plain-MSE LSTM keeps its
orange (categorical slot 2) used everywhere else in this project; the two weighted
variants use slots 6 (green) and 7 (violet), unclaimed elsewhere in this project's
plots, so a reader never confuses "weighted" with an unrelated experiment (TCN's aqua,
the +load magenta, the weight-decay yellow).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRATCH = Path("/tmp/claude-1000/-home-jack-Documents-career/5eee78c0-d81a-4afa-a7f2-56c6fd178b43/scratchpad")

ACTUAL_COLOR = "#1a1a19"
BASELINE_COLOR = "#eb6834"
ALPHA_COLORS = {0.01: "#008300", 0.05: "#4a3aa7"}


def plot_panel(ax, actual, baseline_pred, weighted_preds: dict, title: str) -> None:
    hours = range(len(actual))
    ax.plot(hours, actual, color=ACTUAL_COLOR, lw=2.3, label="actual", zorder=5,
             solid_capstyle="round")
    ax.plot(hours, baseline_pred, color=BASELINE_COLOR, lw=1.7, label="LSTM (plain MSE)",
             alpha=0.95, solid_capstyle="round")
    for alpha, pred in weighted_preds.items():
        ax.plot(hours, pred, color=ALPHA_COLORS[alpha], lw=1.7,
                 label=f"LSTM (spike-weighted, alpha={alpha})", alpha=0.95,
                 solid_capstyle="round")

    ax.set_xlim(0, len(actual) - 1)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("$/MWh")
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    baseline = pd.read_parquet("results/predictions_torch_lstm.parquet")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    b38 = baseline[baseline.fold == 38]
    weighted38 = {a: np.load(SCRATCH / f"pred38_spikeweighted_a{str(a).replace('.', 'p')}.npy") for a in ALPHA_COLORS}
    plot_panel(axes[0], b38["actual"].to_numpy(), b38["prediction"].to_numpy(), weighted38,
               "Worst spike in the dataset (fold 38) — actual peak $2,215")

    b156 = baseline[baseline.fold == 156]
    weighted156 = {a: np.load(SCRATCH / f"pred156_spikeweighted_a{str(a).replace('.', 'p')}.npy") for a in ALPHA_COLORS}
    plot_panel(axes[1], b156["actual"].to_numpy(), b156["prediction"].to_numpy(), weighted156,
               "Calm day (fold 156) — does spike-weighting help or hurt?")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2,
               frameon=False, fontsize=9.5)
    fig.suptitle("Spike-weighted MSE vs. plain MSE, same two folds", fontsize=13,
                 fontweight="bold", y=1.24)
    fig.tight_layout()
    out_path = Path("results") / "spike_weight_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
