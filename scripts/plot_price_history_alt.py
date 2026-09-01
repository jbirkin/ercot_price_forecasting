"""Three alternate views of the full ERCOT price history, all aimed at making
day-to-day variation visible again after the spikes in the plain linear plot
(`scripts/plot_price_history.py`) swallow it.

    python -m scripts.plot_price_history_alt

1. Symlog y-axis, full range — spikes are compressed rather than dropped, so the
   quiet-day structure gets real vertical space without hiding how extreme the
   spikes still are. `symlog` (not plain `log`) because price goes slightly negative.
2. Clipped y-axis (0-150), full time range — spikes are cut off entirely; this view
   trades that off for a true-to-scale look at where the bulk of the data lives.
   Title says explicitly what's clipped so it can't be mistaken for the full range.
3. One representative month, hourly resolution — compressing two years onto one
   line hides the diurnal cycle entirely; zooming into July 2024 shows the actual
   day-to-day (and hour-to-hour) shape a forecaster has to predict.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PRICE_COLOR = "#2a78d6"


def style(ax) -> None:
    ax.set_ylabel("$/MWh")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    df = pd.read_parquet("data/ercot.parquet").sort_index()
    outdir = Path("results")

    # 1. symlog
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df.index, df["price"], color=PRICE_COLOR, lw=0.6)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_title(
        "ERCOT day-ahead price, symlog y-axis (linear below $10) — "
        "full range, quiet days no longer flattened",
        fontsize=11.5, loc="left",
    )
    style(ax)
    fig.savefig(outdir / "price_history_symlog.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. clipped
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df.index, df["price"], color=PRICE_COLOR, lw=0.6)
    ax.set_ylim(0, 150)
    n_clipped = int((df["price"] > 150).sum())
    ax.set_title(
        f"ERCOT day-ahead price, clipped to $0-150 ({n_clipped} of {len(df):,} "
        "hours fall above this and are cut off)",
        fontsize=11.5, loc="left",
    )
    style(ax)
    fig.savefig(outdir / "price_history_clipped.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. one representative month, hourly resolution
    month = df.loc["2024-07-01":"2024-07-31"]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(month.index, month["price"], color=PRICE_COLOR, lw=1.1)
    ax.set_title(
        "ERCOT day-ahead price, July 2024 — one representative month at hourly "
        "resolution, showing the diurnal cycle two years of data compresses away",
        fontsize=11.5, loc="left",
    )
    style(ax)
    fig.savefig(outdir / "price_history_july2024.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    for name in ["price_history_symlog.png", "price_history_clipped.png", "price_history_july2024.png"]:
        print(f"wrote {outdir / name}")


if __name__ == "__main__":
    main()
