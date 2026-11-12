"""Fetch ERCOT's own load, wind and solar forecasts for each forecast day, as they
stood at the day-ahead bid deadline (the last posting before 10:00 Central on the
day before).

    python -m scripts.fetch_ercot_forecasts
    python -m scripts.fetch_ercot_forecasts --start 2024-01-01 --end 2024-01-31

Needs the ERCOT Public Data API credentials in the environment (see CLAUDE.md).
Each finished day is saved to data/ercot_forecasts/days/, so a rerun skips days
already done. The days are then combined into data/ercot_forecasts.parquet.
"""

from __future__ import annotations

import argparse
import io
import pathlib
import time

import pandas as pd

from src.data import (
    _ercot_public_api,
    forecast_day_from_posting,
    last_posting_before_deadline,
)

REPORT_IDS = {
    "load_fc": "np3-565-cd",
    "wind_fc": "np4-732-cd",
    "solar_fc": "np4-737-cd",
}


def list_postings(
    api, report_id: str, start: pd.Timestamp, end: pd.Timestamp
) -> pd.Series:
    """Every posting of one report between start and end: download links, indexed
    by posting time (naive US/Central). Asked for one month at a time."""
    months = pd.date_range(start.normalize().replace(day=1), end, freq="MS")
    found = []
    for month in months:
        next_month = month + pd.offsets.MonthBegin()
        found += api._get_historical_data_links(report_id, month, next_month)
    times = pd.to_datetime([t for _, t in found])
    links = pd.Series([link for link, _ in found], index=times).sort_index()
    return links[~links.index.duplicated()]


def fetch_day(api, postings: dict[str, pd.Series], day: pd.Timestamp) -> pd.DataFrame:
    """The three forecasts for ``day``, one column each, taken from the postings
    made before 10:00 on the previous day (the bid deadline for ``day``)."""
    columns = []
    for report, links in postings.items():
        posted = last_posting_before_deadline(links.index.to_series(), day)
        zipped = api.make_api_call(links[posted], parse_json=False)
        raw = pd.read_csv(io.BytesIO(zipped), compression="zip")
        time.sleep(2)  # stay under ERCOT's rate limit
        columns.append(forecast_day_from_posting(raw, report, day))
    return pd.concat(columns, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--out", default="data/ercot_forecasts.parquet")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    day_dir = out.parent / "ercot_forecasts" / "days"
    day_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(args.start, args.end)
    todo = [d for d in days if not (day_dir / f"{d:%Y-%m-%d}.parquet").exists()]
    print(f"{len(days)} days, {len(todo)} still to fetch")

    if todo:
        api = _ercot_public_api()
        api.initial_delay, api.max_retries = 2.0, 8  # back off 2s, 4s, ... ~8min
        first, last = todo[0] - pd.Timedelta(days=1), todo[-1]
        postings = {
            r: list_postings(api, rid, first, last) for r, rid in REPORT_IDS.items()
        }
        for day in todo:
            path = day_dir / f"{day:%Y-%m-%d}.parquet"
            try:
                fetch_day(api, postings, day).to_parquet(path)
                print(f"{day:%Y-%m-%d} done")
            except Exception as err:
                print(f"{day:%Y-%m-%d} FAILED: {type(err).__name__}: {err}")

    files = [day_dir / f"{d:%Y-%m-%d}.parquet" for d in days]
    missing = [f.stem for f in files if not f.exists()]
    if missing:
        print(f"{len(missing)} days still missing (rerun to retry): {missing[:10]}")
        return
    df = pd.concat(pd.read_parquet(f) for f in files)
    df.to_parquet(out)
    n_nan = int(df.isna().sum().sum())
    print(f"wrote {out}: {len(df)} hours, {n_nan} missing values")


if __name__ == "__main__":
    main()
