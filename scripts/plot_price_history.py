"""Full-history plot of ERCOT day-ahead price, for orienting future work.

    python -m scripts.plot_price_history

One series, plain line — this is a context plot, not a comparison, so it uses the
dataviz skill's categorical slot 1 (blue) rather than a hue reserved for a specific
model elsewhere in this project's plots.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PRICE_COLOR = "#2a78d6"


def main() -> None:
    df = pd.read_parquet("data/ercot.parquet").sort_index()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df.index, df["price"], color=PRICE_COLOR, lw=0.6)

    ax.set_ylabel("$/MWh")
    ax.set_title(
        f"ERCOT day-ahead price, {df.index.min().date()} to {df.index.max().date()} "
        f"({len(df):,} hours)",
        fontsize=12, loc="left",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    out_path = Path("results") / "price_history_full.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")
    print(f"price range: {df['price'].min():.2f} to {df['price'].max():.2f}")


if __name__ == "__main__":
    main()
