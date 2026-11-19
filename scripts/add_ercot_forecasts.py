"""Add ERCOT's own load, wind and solar forecasts, and net load (load minus
wind minus solar), to the backtest data file.

python -m scripts.add_ercot_forecasts"""

from __future__ import annotations

import pandas as pd

base = pd.read_parquet("data/ercot_2024_2025_fc.parquet")
forecasts = pd.read_parquet("data/ercot_forecasts.parquet")
out = base.join(forecasts, how="left")
out["net_load_fc"] = out["load_fc"] - out["wind_fc"] - out["solar_fc"]
assert out.notna().all().all(), "some hours have no ERCOT forecast"
out.to_parquet("data/ercot_2024_2025_fc_ercot.parquet")
print(f"{len(out)} hours, columns {list(out.columns)}")
