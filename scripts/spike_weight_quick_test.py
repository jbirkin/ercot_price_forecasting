"""Quick check of spike-weighted MSE (spike_alpha) on the two canonical folds used
throughout this project: fold 38 (worst spike, actual peak $2,215) and fold 156
(calmest day, actual range $16-29).

    python -m scripts.spike_weight_quick_test

Reuses the existing baseline (results/predictions_torch_lstm.parquet, spike_alpha=0,
already trained under the real 640-fold run) rather than retraining it — only the
spike_alpha=0.01 variant is trained fresh here, at the same two training origins
(28 and 154) that back folds 38 and 156 under refit_every=14. Mirrors the earlier
weight_decay experiment's structure for the same reason: isolate exactly one changed
variable against a result already on disk.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.refit import PeriodicRefit
from src.torch_lstm import TorchLSTMForecaster

TRAIN_HOURS = 90 * 24
STEP = 24
ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01


def origin_for_fold(fold: int) -> int:
    return TRAIN_HOURS + fold * STEP


def run_pair(df: pd.DataFrame, train_fold: int, target_fold: int, alpha: float) -> tuple[np.ndarray, float]:
    wrapper = PeriodicRefit.factory(
        lambda: TorchLSTMForecaster(lookback=168, epochs=60, hidden=64, spike_alpha=alpha),
        refit_every=14, horizon=24,
    )()
    train_origin = origin_for_fold(train_fold)
    wrapper.fit(df.iloc[train_origin - TRAIN_HOURS : train_origin])  # real fit
    target_origin = origin_for_fold(target_fold)
    wrapper.fit(df.iloc[target_origin - TRAIN_HOURS : target_origin])  # refresh only
    preds = wrapper.predict(24)
    actual = df.iloc[target_origin : target_origin + 24]["price"].to_numpy()
    mae = float(np.mean(np.abs(preds - actual)))
    return preds, mae


def main() -> None:
    df = pd.read_parquet("data/ercot.parquet").sort_index()

    print("training spike-weighted (alpha=%.3f) model at origin 28, predicting fold 38 ..." % ALPHA)
    pred38, mae38 = run_pair(df, train_fold=28, target_fold=38, alpha=ALPHA)
    print(f"  fold 38  weighted MAE: {mae38:.2f}")

    print("training spike-weighted (alpha=%.3f) model at origin 154, predicting fold 156 ..." % ALPHA)
    pred156, mae156 = run_pair(df, train_fold=154, target_fold=156, alpha=ALPHA)
    print(f"  fold 156 weighted MAE: {mae156:.2f}")

    baseline = pd.read_parquet("results/predictions_torch_lstm.parquet")
    for fold, pred in [(38, pred38), (156, pred156)]:
        base_fold = baseline[baseline.fold == fold]
        base_mae = float(np.mean(np.abs(base_fold["actual"] - base_fold["prediction"])))
        print(f"fold {fold}: baseline (alpha=0) MAE {base_mae:.2f}  vs  weighted MAE "
              f"{mae38 if fold == 38 else mae156:.2f}")

    tag = str(ALPHA).replace(".", "p")
    scratch = "/tmp/claude-1000/-home-jack-Documents-career/5eee78c0-d81a-4afa-a7f2-56c6fd178b43/scratchpad"
    np.save(f"{scratch}/pred38_spikeweighted_a{tag}.npy", pred38)
    np.save(f"{scratch}/pred156_spikeweighted_a{tag}.npy", pred156)


if __name__ == "__main__":
    main()
