"""Data access: real ERCOT prices via gridstatus, plus a synthetic fallback.

The synthetic generator lets the backtest harness run end-to-end with no network,
so the pipeline can be developed and tested offline.

Real-data notes (verified against gridstatus 0.36.0, ERCOT):
  * Day-ahead hub LMP: ``Ercot.get_dam_spp(year)`` — full-year historical archive
    (report NP4-190). The realtime ``get_spp(market="DAY_AHEAD_HOURLY", ...)`` path
    only queries the recent MIS document archive (filtered by *publish* date), so it
    cannot reach back a year or two. Use the yearly DAM archive for backfills.
  * System load: ``Ercot.get_hourly_load_post_settlements(...)`` — reads ERCOT's
    settled hourly load-history zips (full years). We keep the system-wide ``ERCOT``
    column as ``load``.
  * Wind/solar *generation*: the hourly actual/forecast reports
    (``get_wind_actual_and_forecast_hourly`` etc.) are rolling ~48h MIS documents and
    do NOT backfill 1-2 years in this version, so historical renewables generation is
    not included. ``net_load`` features therefore fall back to load alone. This is an
    honest data-availability limitation, not a modelling choice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


PRICE_COL = "price"


def make_synthetic_prices(
    start: str = "2023-01-01",
    periods: int = 24 * 365,
    freq: str = "h",
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic hourly prices with daily + weekly seasonality and spiky tails.

    Roughly mimics ERCOT behaviour: a diurnal shape, weekday/weekend difference,
    occasional scarcity spikes, and rare negative prices. Returns a DataFrame
    indexed by a tz-aware hourly DatetimeIndex with a single `price` column plus
    a couple of exogenous signals (`load`, `renewables`) for feature work.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=periods, freq=freq, tz="US/Central")

    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()

    # Diurnal load shape: morning + evening peaks, overnight trough.
    diurnal = (
        10 * np.sin((hour - 7) / 24 * 2 * np.pi)
        + 6 * np.sin((hour - 18) / 24 * 2 * np.pi)
    )
    weekend = np.where(dow >= 5, -8.0, 0.0)
    renewables = np.clip(
        20 + 15 * np.sin((hour - 13) / 24 * 2 * np.pi) + rng.normal(0, 4, periods),
        0,
        None,
    )
    load = 40 + diurnal + weekend + rng.normal(0, 3, periods)
    net_load = load - renewables

    base = 25 + 1.2 * net_load
    noise = rng.normal(0, 5, periods)
    price = base + noise

    # Scarcity spikes when net load is high.
    spike_mask = net_load > np.quantile(net_load, 0.97)
    price[spike_mask] += rng.gamma(shape=2.0, scale=120.0, size=spike_mask.sum())

    # Rare negative prices (renewable oversupply).
    neg_mask = net_load < np.quantile(net_load, 0.02)
    price[neg_mask] -= rng.gamma(shape=2.0, scale=20.0, size=neg_mask.sum())

    return pd.DataFrame(
        {PRICE_COL: price, "load": load, "renewables": renewables},
        index=idx,
    )


def _years_in_range(start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    return list(range(start.year, end.year + 1))


def load_ercot_prices(
    start: str,
    end: str,
    location: str = "HB_HOUSTON",
) -> pd.DataFrame:
    """Fetch ERCOT day-ahead hourly hub LMP for `location` over [start, end).

    Uses the full-year DAM SPP archive (``get_dam_spp``) for each year touched by
    the range, filters to `location`, and returns a DataFrame indexed by tz-aware
    hourly ``Interval Start`` with a single ``price`` column.
    """
    import gridstatus  # imported lazily so offline/synthetic work needs no install

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    iso = gridstatus.Ercot()

    frames = []
    for year in _years_in_range(start_ts, end_ts):
        spp = iso.get_dam_spp(year)
        spp = spp[spp["Location"] == location]
        frames.append(spp[["Interval Start", "SPP"]])

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"SPP": PRICE_COL, "Interval Start": "ts"})
    df = df.set_index("ts").sort_index()
    df.index.name = None
    # Slice to the requested window (localize the bounds to the data tz).
    tz = df.index.tz
    df = df.loc[start_ts.tz_localize(tz) : end_ts.tz_localize(tz)]
    return df[[PRICE_COL]]


def load_ercot_load(start: str, end: str) -> pd.DataFrame:
    """Fetch ERCOT settled system-wide hourly load over [start, end).

    Returns a DataFrame indexed by tz-aware hourly ``Interval Start`` with a single
    ``load`` column (the system-wide ``ERCOT`` total, MW).
    """
    import gridstatus

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    iso = gridstatus.Ercot()

    frames = []
    for year in _years_in_range(start_ts, end_ts):
        ld = iso.get_hourly_load_post_settlements(f"{year}-01-01", f"{year}-12-31")
        frames.append(ld[["Interval Start", "ERCOT"]])

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"ERCOT": "load", "Interval Start": "ts"})
    df = df.set_index("ts").sort_index()
    df.index.name = None
    df = df[~df.index.duplicated(keep="first")]
    tz = df.index.tz
    df = df.loc[start_ts.tz_localize(tz) : end_ts.tz_localize(tz)]
    return df[["load"]]


def load_ercot_dataset(
    start: str,
    end: str,
    location: str = "HB_HOUSTON",
    with_load: bool = True,
) -> pd.DataFrame:
    """Assemble the modelling frame: day-ahead hub price + (optional) system load.

    Joins load onto the price index (left join on the hourly timestamp). Renewables
    generation is intentionally absent — see the module docstring for why it is not
    historically retrievable through gridstatus 0.36.
    """
    prices = load_ercot_prices(start, end, location=location)
    if not with_load:
        return prices
    load = load_ercot_load(start, end)
    df = prices.join(load, how="left")
    return df
