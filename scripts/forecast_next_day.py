"""Produce a next-day forecast for the live dashboard tab.

Distinct from scripts/run_models.py, which backtests: that walks a rolling origin
through history where the answer is already known and scores every fold. This fits
once on the most recent window and predicts hours that have not happened yet, so
there is nothing to score against until tomorrow arrives.

Models are the cheap ones, refit from scratch each run. seasonal_naive_24h is
included deliberately: it wins on MAE over the full backtest, and a live page showing
only the learned models would quietly omit the project's headline finding.

    python -m scripts.forecast_next_day
    python -m scripts.forecast_next_day --data data/ercot.parquet --out results/live
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.baselines import SeasonalNaive
from src.gbm import GBMForecaster, LinearRegressionForecaster

# Cheap enough to refit weekly. tf_tcn is excluded: it costs an order of magnitude
# more and is the worst performer in the backtest.
LIVE_MODELS = (
    "seasonal_naive_24h",
    "ridge",
    "gbm",
    "torch_lstm",
    "ridge_ercot",
    "gbm_ercot",
)

# ERCOT's own load, wind and solar forecasts, from scripts/fetch_ercot_forecasts.py.
# The *_ercot models see them for every training hour and for the forecast day; each
# was posted before 10:00 Central on the day before the hour it forecasts.
ERCOT_FC = ("load_fc", "wind_fc", "solar_fc")
ERCOT_MODELS = {"ridge_ercot", "gbm_ercot"}


def build_model(name: str, exog: tuple[str, ...], epochs: int, lookback: int):
    if name == "seasonal_naive_24h":
        return SeasonalNaive(season=24)
    if name == "ridge":
        return LinearRegressionForecaster()
    if name == "gbm":
        return GBMForecaster()
    if name == "ridge_ercot":
        return LinearRegressionForecaster(future_exog=ERCOT_FC)
    if name == "gbm_ercot":
        return GBMForecaster(future_exog=ERCOT_FC)
    if name == "torch_lstm":
        from src.torch_lstm import TorchLSTMForecaster

        return TorchLSTMForecaster(lookback=lookback, epochs=epochs, exog=exog)
    raise ValueError(f"unknown model {name!r}")


def fit_predict_with_forecasts(
    model, history: pd.DataFrame, ercot_fc: pd.DataFrame, target_index
):
    """Fit on history with ERCOT's forecasts joined on, then predict the target hours
    from the forecasts for those hours. Fails, rather than training on fewer rows,
    if any training or target hour has no forecast."""
    train = history.join(ercot_fc, how="left")
    missing = train[list(ERCOT_FC)].isna().any(axis=1)
    if missing.any():
        first = train.index[missing][0]
        raise ValueError(f"{int(missing.sum())} training hours lack a forecast "
                         f"(first {first})")
    future = ercot_fc.reindex(target_index)
    if future.isna().any().any():
        raise ValueError(f"no ERCOT forecast for the target day {target_index[0]}")
    return model.fit(train).predict(len(target_index), known_future=future)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ercot.parquet")
    ap.add_argument("--out", default="results/live")
    ap.add_argument("--train-days", type=int, default=90)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--lookback", type=int, default=168)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--exog", nargs="*", default=["load", "temp_c"])
    ap.add_argument("--ercot-forecasts", default=None,
                    help="parquet of ERCOT's forecasts; without it the *_ercot "
                    "models are skipped")
    args = ap.parse_args()

    df = pd.read_parquet(args.data).sort_index()
    history = df.iloc[-args.train_days * 24 :]
    exog = tuple(c for c in args.exog if c in history.columns)
    ercot_fc = None
    if args.ercot_forecasts and Path(args.ercot_forecasts).exists():
        ercot_fc = pd.read_parquet(args.ercot_forecasts)[list(ERCOT_FC)]
    elif args.ercot_forecasts:
        print(f"no file at {args.ercot_forecasts}; the *_ercot models will be skipped")

    # The forecast covers the hours immediately after the data ends. If the cache is
    # stale these are in the past, which is correct behaviour rather than a bug: the
    # job forecasts forward from whatever it was given, and the metadata below records
    # the cutoff so a reader can see how current it actually is.
    step = history.index[1] - history.index[0]
    target_index = pd.date_range(
        history.index[-1] + step, periods=args.horizon, freq=step
    )

    print(f"history: {history.index[0]} .. {history.index[-1]}  ({len(history)} hours)")
    print(f"forecasting: {target_index[0]} .. {target_index[-1]}")
    print(f"exog available: {exog or '(none)'}\n")

    frames = []
    for name in LIVE_MODELS:
        if name in ERCOT_MODELS and ercot_fc is None:
            print(f"  {name:20s} skipped: no --ercot-forecasts file")
            continue
        try:
            model = build_model(name, exog, args.epochs, args.lookback)
            if name in ERCOT_MODELS:
                preds = fit_predict_with_forecasts(
                    model, history, ercot_fc, target_index
                )
            else:
                preds = model.fit(history).predict(args.horizon)
        except Exception as exc:  # one failing model must not lose the others
            print(f"  {name:20s} FAILED: {type(exc).__name__}: {exc}")
            continue
        frames.append(
            pd.DataFrame({"model": name, "prediction": preds}, index=target_index)
        )
        print(f"  {name:20s} peak ${max(preds):8,.2f} at {target_index[preds.argmax()]:%H:%M}")

    if not frames:
        raise SystemExit("every model failed; nothing written")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = pd.concat(frames)
    result.index.name = "timestamp"
    result.to_csv(out / "next_day_forecast.csv")

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": args.data,
        "data_ends": str(history.index[-1]),
        "forecast_start": str(target_index[0]),
        "forecast_end": str(target_index[-1]),
        "train_days": args.train_days,
        "exog": list(exog),
        "ercot_forecasts": args.ercot_forecasts,
        "models": sorted(result["model"].unique()),
    }
    (out / "forecast_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nWrote {out}/next_day_forecast.csv and forecast_meta.json")


if __name__ == "__main__":
    main()
