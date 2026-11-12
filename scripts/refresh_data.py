"""Build the live job's data file from sources that are current to today.

Distinct from scripts/pull_data.py, which builds the multi-year backtest dataset from
ERCOT's archives. Those lag by days to weeks; this reads the Public Data API and writes
a short, recent window for scripts/forecast_next_day.py to fit on.

Meant to run on the morning of day D, before the day-ahead market for D+1 closes at
10:00 Central. At that point day D's prices are published in full but its load and
temperature are not, so load and temperature are lagged by 24 hours (see
src.data.lag_columns). The file then ends at 23:00 on day D with no missing values,
and the forecast script's "next 24 hours" is day D+1.

    python -m scripts.refresh_data
    python -m scripts.refresh_data --days 120 --out data/live.parquet
    python -m scripts.refresh_data --backfill live-data/backfill

The API sometimes never publishes a day. Those days are fetched from ERCOT's website
instead (same reports, same numbers) and, with --backfill, kept so that later runs
still have them once the website stops serving them.

Needs the three ERCOT_* credentials in the environment (see CLAUDE.md).
"""
from __future__ import annotations

import argparse
import pathlib

import pandas as pd

from src.data import (
    fill_missing_days,
    fill_unpublished_lag,
    lag_columns,
    load_ercot_actual_load,
    load_ercot_recent_prices,
    load_ercot_website_load,
    load_ercot_website_prices,
    load_weather,
)

EXOG = ["load", "temp_c"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=100,
                    help="days of history to fetch; the forecast script trains on 90")
    ap.add_argument("--location", default="HB_HOUSTON")
    ap.add_argument("--exog-lag-hours", type=int, default=24)
    # Not data/ercot.parquet: that is the backtest dataset, and overwriting it with a
    # 100-day window would silently break every backtest run locally.
    ap.add_argument("--out", default="data/live.parquet")
    ap.add_argument("--backfill", type=pathlib.Path, default=None,
                    help="folder that keeps days fetched from ERCOT's website, so a day "
                         "the API never publishes survives the website's 14-day window")
    args = ap.parse_args()

    today = pd.Timestamp.now(tz="US/Central").normalize().tz_localize(None)
    start = (today - pd.Timedelta(days=args.days)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")
    yesterday = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    store = (lambda name: args.backfill / name) if args.backfill else (lambda name: None)

    prices = load_ercot_recent_prices(start, end, location=args.location)
    load = load_ercot_actual_load(start, end)
    # Days the API is missing come from ERCOT's website instead (see src.data). Load
    # is only checked through yesterday: today's is never published by run time.
    prices, price_days = fill_missing_days(
        prices, start, end, lambda day: load_ercot_website_prices(day, args.location),
        store=store("prices.csv"),
    )
    load, load_days = fill_missing_days(
        load, start, yesterday, load_ercot_website_load, store=store("load.csv"),
    )
    for name, days in (("prices", price_days), ("load", load_days)):
        if days:
            print(f"{name}: filled from ERCOT's website: {[f'{d:%Y-%m-%d}' for d in days]}")

    # Without today's prices the file would end yesterday, and the "next 24 hours"
    # would be today: a day whose prices are already public.
    expected_end = (today + pd.Timedelta(days=1)).tz_localize("US/Central") - pd.Timedelta(hours=1)
    if prices.index[-1] < expected_end:
        raise SystemExit(
            f"prices end at {prices.index[-1]}, expected {expected_end}: today's "
            "day-ahead prices are not published yet"
        )
    # Through the start of today is enough: after the 24h lag, the last row (23:00
    # today) needs yesterday's 23:00. The archive rejects end dates in the future.
    weather = load_weather(start, end)

    df = prices.join(load, how="left").join(weather, how="left")
    df = lag_columns(df, EXOG, hours=args.exog_lag_hours)
    # The first `exog-lag-hours` rows have nothing to lag from.
    df = df.loc[df[EXOG].notna().all(axis=1).idxmax():]
    df, n_unpublished = fill_unpublished_lag(df, EXOG, args.exog_lag_hours, today)
    if n_unpublished:
        print(f"clock change: {n_unpublished} hour(s) filled from {args.exog_lag_hours}h further back")

    print(f"prices : {prices.index[0]} .. {prices.index[-1]}  ({len(prices)} rows)")
    print(f"load   : {load.index[0]} .. {load.index[-1]}  ({len(load)} rows)")
    print(f"weather: {weather.index[0]} .. {weather.index[-1]}  ({len(weather)} rows)")

    # Fail loudly rather than write a file the forecast would quietly train on: a gap
    # here means a source had not published yet, or the run happened too early.
    missing = df.isna().sum()
    if missing.any():
        last_complete = df.dropna().index[-1]
        raise SystemExit(
            f"missing values after lagging: {missing[missing > 0].to_dict()}; "
            f"last complete hour is {last_complete}"
        )
    steps = df.index.tz_convert("UTC").to_series().diff().dropna()
    if not (steps == pd.Timedelta("1h")).all():
        raise SystemExit(f"index is not continuous hourly: {int((steps != pd.Timedelta('1h')).sum())} irregular steps")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"\nWrote {len(df)} rows to {out}: {df.index[0]} .. {df.index[-1]}")
    print(f"  cols: {list(df.columns)}  (load, temp_c lagged {args.exog_lag_hours}h)")


if __name__ == "__main__":
    main()
