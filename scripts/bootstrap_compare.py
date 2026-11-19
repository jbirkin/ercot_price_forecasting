"""Paired bootstrap: is the new run better than the old one by more than luck?

Redraws the test days with replacement, recomputes every headline metric for both
runs on the same redrawn days, and reports the middle 95% of "new minus old".

With --block N the days are redrawn in runs of N consecutive days (a circular block
bootstrap), so spells of similar weather stay together. --block 1 is the plain
day-by-day bootstrap.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.metrics import summarize

METRICS = [
    "mae",
    "rmse",
    "spike_precision",
    "spike_recall",
    "spike_f1",
    "dispatch_capture_ratio",
]

LOWER_IS_BETTER = {"mae", "rmse"}


def by_day(preds: pd.DataFrame, column: str) -> np.ndarray:
    """One row per test day, one column per hour."""
    return preds[column].to_numpy().reshape(-1, 24)


def score(actual: np.ndarray, pred: np.ndarray, pick: np.ndarray) -> dict:
    frame = pd.DataFrame(
        {"actual": actual[pick].ravel(), "prediction": pred[pick].ravel()}
    )
    return summarize(frame)


def block_pick(rng: np.random.Generator, n_days: int, block: int) -> np.ndarray:
    """Day numbers for one redraw: random runs of `block` consecutive days.

    The test period is treated as a loop, so a run starting near the end wraps
    round to the first days. Runs are joined and trimmed to n_days.
    """
    n_blocks = -(-n_days // block)  # n_days / block, rounded up
    starts = rng.integers(0, n_days, size=n_blocks)
    days = (starts[:, None] + np.arange(block)) % n_days
    return days.ravel()[:n_days]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("old", help="predictions parquet of the baseline run")
    ap.add_argument("new", help="predictions parquet of the new run")
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=1, help="days per block")
    args = ap.parse_args()

    old = pd.read_parquet(args.old)
    new = pd.read_parquet(args.new)
    if not old.index.equals(new.index):
        raise ValueError("the two runs do not cover the same hours")

    actual = by_day(old, "actual")
    pred_old = by_day(old, "prediction")
    pred_new = by_day(new, "prediction")
    n_days = len(actual)

    rng = np.random.default_rng(args.seed)
    diffs = []
    for _ in range(args.draws):
        pick = block_pick(rng, n_days, args.block)
        a = score(actual, pred_old, pick)
        b = score(actual, pred_new, pick)
        diffs.append({m: b[m] - a[m] for m in METRICS})
    diffs = pd.DataFrame(diffs)

    every_day = np.arange(n_days)
    full_old = score(actual, pred_old, every_day)
    full_new = score(actual, pred_new, every_day)
    print(f"{n_days} days, {args.draws} draws, blocks of {args.block} days\n")
    for m in METRICS:
        diff = full_new[m] - full_old[m]
        lo, hi = np.percentile(diffs[m], [2.5, 97.5])
        if lo <= 0 <= hi:
            verdict = "can't tell apart"
        elif (hi < 0) == (m in LOWER_IS_BETTER):
            verdict = "better"
        else:
            verdict = "worse"
        print(f"{m:24s} {diff:+7.3f}   95% [{lo:+7.3f}, {hi:+7.3f}]  {verdict}")


if __name__ == "__main__":
    main()
