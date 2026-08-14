"""Fetch and cache real ERCOT day-ahead hub prices (+ system load) via gridstatus.

    python -m scripts.pull_data --start 2024-01-01 --end 2025-12-31

Verified against gridstatus 0.36.0 — prices come from the yearly DAM SPP archive
(get_dam_spp) and load from the settled load-history archive
(get_hourly_load_post_settlements). See src/data.py for the API notes. Historical
wind/solar generation is not available through this version, so it is not pulled.
Output is written to data/ercot.parquet (gitignored).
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
    ap.add_argument("--out", default="data/ercot.parquet")
    args = ap.parse_args()

    df = load_ercot_dataset(
        args.start, args.end, location=args.location, with_load=not args.no_load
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
