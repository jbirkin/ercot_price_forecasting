"""Actual vs. predicted, model by model, on two contrasting days.

    python -m scripts.plot_prediction_comparison

Two panels: the worst spike in the dataset (fold 38, actual peak $2,215) and a day
where the ACTUAL price barely moves (fold 156, actual range $16-29). The pairing isn't
"broken vs. working" — it's two different failure modes. On the spike day the neural
models are nearly flat, refusing to react. On the calm day they do the opposite: they
chase noise that isn't there. Verified across all 11 calm-day folds (actual range <$15)
before trusting fold 156 as representative, not a cherry-pick: LSTM's MAE on calm days
is $16.58, *worse* than its $12.59 overall average; naive's calm-day MAE is $5.52, far
better than its own overall average. Naive does best exactly when there's nothing to
predict; the LSTM does worst.

Colors are the dataviz skill's default categorical order, slots 1-3 (blue/orange/aqua) —
already validated for adjacent-pair line charts at CVD Delta E 9.1 (light). `actual` is
deliberately NOT drawn from that set: it's the reference the model lines are judged
against, not a fourth competing series, so it gets a solid dark line instead of a hue.

Uses a single shared legend rather than end-of-line labels: on the spike panel every
model's prediction sits within a few dollars of zero while actual towers at 2,215, so
direct labels collide into unreadable overlap. A legend has no such failure mode.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MODELS = {
    "seasonal_naive_24h": ("naive (yesterday)", "#2a78d6"),
    "torch_lstm":         ("LSTM",              "#eb6834"),
    "tf_tcn":              ("temporal CNN",      "#1baf7a"),
}
ACTUAL_COLOR = "#1a1a19"


def load_fold(outdir: Path, fold: int) -> dict[str, pd.DataFrame]:
    out = {}
    for name in MODELS:
        df = pd.read_parquet(outdir / f"predictions_{name}.parquet")
        out[name] = df[df.fold == fold]
    return out


def plot_panel(ax, data: dict[str, pd.DataFrame], title: str) -> None:
    any_df = next(iter(data.values()))
    hours = range(len(any_df))
    ax.plot(hours, any_df["actual"].to_numpy(), color=ACTUAL_COLOR, lw=2.5,
            label="actual", zorder=5, solid_capstyle="round")

    for name, (label, color) in MODELS.items():
        vals = data[name]["prediction"].to_numpy()
        ax.plot(hours, vals, color=color, lw=1.8, label=label, alpha=0.95,
                solid_capstyle="round")

    ax.set_xlim(0, len(any_df) - 1)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("$/MWh")
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    outdir = Path("results")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    spike = load_fold(outdir, fold=38)
    calm = load_fold(outdir, fold=156)

    plot_panel(axes[0], spike, "Worst spike in the dataset (fold 38) — actual peak $2,215")
    plot_panel(axes[1], calm, "Actual is calm (fold 156) — the neural models aren't")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=4, frameon=False, fontsize=10)

    fig.suptitle("Two different ways to be wrong", fontsize=13, fontweight="bold", y=1.16)
    fig.tight_layout()
    out_path = outdir / "prediction_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
