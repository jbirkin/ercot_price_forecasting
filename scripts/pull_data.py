"""Fetch and cache real ERCOT day-ahead hub prices (+ load, + weather).

    python -m scripts.pull_data --start 2024-01-01 --end 2025-12-31
    python -m scripts.pull_data --start 2024-01-01 --end 2025-12-31 --with-weather

Prices/load verified against gridstatus 0.36.0 — see src/data.py for the API notes.
Historical wind/solar generation is not available through gridstatus, so it is not
pulled. Weather (temp_c) comes from Open-Meteo's free historical archive instead,
not gridstatus/ERCOT. Output is written to data/ercot.parquet (gitignored).
"""
from __future__ import annotations

import argparse
import pathlib

from src.data import load_ercot_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--location", default="HB_HOUSTON")
    ap.add_argument("--no-load", action="store_true", help="skip exogenous load")
    ap.add_argument("--with-weather", action="store_true", help="add Houston temp_c")
    ap.add_argument("--with-weather-forecast", action="store_true",
                    help="add temp_c_fc, the day-ahead forecast vintage")
    ap.add_argument("--out", default="data/ercot.parquet")
    args = ap.parse_args()

    df = load_ercot_dataset(
        args.start,
        args.end,
        location=args.location,
        with_load=not args.no_load,
        with_weather=args.with_weather,
        with_weather_forecast=args.with_weather_forecast,
    )
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)

    n_missing = int(df.isna().any(axis=1).sum())
    print(f"Wrote {len(df)} rows to {out}")
    print(f"  range : {df.index.min()} .. {df.index.max()}")
    print(f"  cols  : {list(df.columns)}")
    if n_missing:
        print(f"  note  : {n_missing} rows have a missing value (price/load gaps)")


if __name__ == "__main__":
    main()
