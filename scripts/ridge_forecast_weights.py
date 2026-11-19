"""Ridge's weights on ERCOT's forecasts, refitted at every walk-forward origin.

Fits the three-forecast ridge (load_fc, wind_fc, solar_fc) and the net-load ridge
(net_load_fc) on the same 90-day windows the backtest uses, and prints each forecast's
weight in $/MWh per GW, undoing the StandardScaler so the numbers are in real units.

python -m scripts.ridge_forecast_weights"""

from __future__ import annotations

import pandas as pd

from src.gbm import LinearRegressionForecaster

DATA = "data/ercot_2024_2025_fc_ercot.parquet"
TRAIN_HOURS, HORIZON = 90 * 24, 24
MODELS = {"three": ("load_fc", "wind_fc", "solar_fc"), "net": ("net_load_fc",)}

df = pd.read_parquet(DATA)
rows = []
origin = TRAIN_HOURS
while origin + HORIZON <= len(df):
    history = df.iloc[origin - TRAIN_HOURS : origin]
    row = {"origin": df.index[origin]}
    for tag, cols in MODELS.items():
        pipe = LinearRegressionForecaster(future_exog=cols).fit(history).model
        scaler, ridge = pipe.named_steps["standardscaler"], pipe.named_steps["ridge"]
        names = list(scaler.feature_names_in_)
        for c in cols:
            i = names.index(c)
            row[f"{tag}:{c}"] = ridge.coef_[i] / scaler.scale_[i] * 1000  # per GW
    rows.append(row)
    origin += HORIZON

w = pd.DataFrame(rows).set_index("origin")
print(f"{len(w)} fits, weights in $/MWh per GW\n")
print(w.describe(percentiles=[0.1, 0.5, 0.9]).loc[["mean", "10%", "50%", "90%"]].T.round(2))
signs = (w["three:load_fc"] > 0) & (w["three:wind_fc"] < 0) & (w["three:solar_fc"] < 0)
print(f"\nfits with load +, wind -, solar -: {signs.mean():.3f}")
quarter = w.index.tz_localize(None).to_period("Q")
print("\nmedian by quarter of the forecast origin:")
print(w.groupby(quarter).median().round(2))
