#!/usr/bin/env bash
# Full-settings backtest of the known-ahead covariate architecture.
#
# Two variants, both against the preserved baseline on master (which has no horizon
# block at all). Production settings throughout -- train_days=90, epochs=60,
# refit_every=14 -- so results are comparable to results/experiments/baseline_640/.
#
# Input is the frozen snapshot plus temp_c_fc, whose price/load/temp columns are
# byte-identical to the baseline's input, so differences cannot come from the data.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

DATA=data/ercot_2024_2025_fc.parquet
COMMON=(--real --data "$DATA" --models torch_lstm --exog load temp_c)

echo "=== $(date '+%F %T') variant A: horizon calendar only ==="
python -m scripts.run_models "${COMMON[@]}" --out results/experiments/future_cal

echo "=== $(date '+%F %T') variant B: horizon calendar + weather forecast ==="
python -m scripts.run_models "${COMMON[@]}" --future-exog temp_c_fc \
    --out results/experiments/future_cal_fc

echo "=== $(date '+%F %T') done ==="
