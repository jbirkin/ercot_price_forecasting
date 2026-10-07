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
  * Temperature: pulled separately from Open-Meteo's historical archive
    (``archive-api.open-meteo.com``, ERA5 reanalysis), not gridstatus/ERCOT. Free, no
    API key, full multi-year backfill. Single Houston point (29.76, -95.37), matching
    the Houston price hub rather than the system-wide load.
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
    doy = idx.dayofyear.to_numpy()

    # Diurnal load shape: morning + evening peaks, overnight trough.
    diurnal = 10 * np.sin((hour - 7) / 24 * 2 * np.pi) + 6 * np.sin(
        (hour - 18) / 24 * 2 * np.pi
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

    # add temperature in degrees Celsius
    temp_mean, temp_std = 21.8, 7.4
    temp_min, temp_max = -8.8, 37.5
    temp_c = np.cos((doy - 210) / 365 * 2 * np.pi) * (temp_max - temp_min) / 2 + (
        temp_mean
    )

    # Scarcity spikes when net load is high.
    spike_mask = net_load > np.quantile(net_load, 0.97)
    price[spike_mask] += rng.gamma(shape=2.0, scale=120.0, size=spike_mask.sum())

    # Rare negative prices (renewable oversupply).
    neg_mask = net_load < np.quantile(net_load, 0.02)
    price[neg_mask] -= rng.gamma(shape=2.0, scale=20.0, size=neg_mask.sum())

    return pd.DataFrame(
        {PRICE_COL: price, "load": load, "temp_c": temp_c, "renewables": renewables},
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


def _hour_ending_to_interval_start(
    operating_day: pd.Series, hour_ending: pd.Series, dst_flag: pd.Series
) -> pd.DatetimeIndex:
    """Convert ERCOT's (OperatingDay, HourEnding, DSTFlag) triple to the tz-aware
    ``US/Central`` timestamp at which each hour *starts*.

    Raw rows look like this (verified against the live API, 2026-10-05):

        OperatingDay  HourEnding  DSTFlag
        2025-06-10    01:00       False     <- the hour 00:00-01:00
        2025-06-10    24:00       False     <- the hour 23:00-24:00, same day
        2025-11-02    02:00       False     <- fall-back: 01:00-02:00, first pass (CDT)
        2025-11-02    02:00       True      <- fall-back: 01:00-02:00, repeated (CST)

    Spring-forward days simply have no ``03:00`` row (23 rows); fall-back days have
    the duplicated ``02:00`` (25 rows).
    """
    hour = hour_ending.str[:2].astype(int) - 1
    naive = pd.to_datetime(operating_day) + pd.to_timedelta(hour, unit="h")
    local = naive.dt.tz_localize("US/Central", ambiguous=~dst_flag)

    return pd.DatetimeIndex(local)


def _ercot_public_api():
    """Return a gridstatus client for ERCOT's Public Data API, failing early and by
    name if a credential is missing (gridstatus's own error is less direct)."""
    import os

    from gridstatus.ercot_api.ercot_api import ErcotAPI

    needed = (
        "ERCOT_API_USERNAME",
        "ERCOT_API_PASSWORD",
        "ERCOT_PUBLIC_API_SUBSCRIPTION_KEY",
    )
    missing = [name for name in needed if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"missing environment variables: {missing}")
    return ErcotAPI()


def load_ercot_actual_load(start: str, end: str) -> pd.DataFrame:
    """Fetch ERCOT actual system-wide hourly load for operating days ``start`` through
    ``end`` INCLUSIVE, from the Public Data API (``np6-345-cd``).

    Unlike `load_ercot_load` (settled, ~25 days behind) this is published the next
    operating day, which is what a live forecast needs. It runs ~0.56% higher than the
    settled series (logbook, 2026-10-05), so the two are not interchangeable.

    Needs ERCOT_API_USERNAME, ERCOT_API_PASSWORD and ERCOT_PUBLIC_API_SUBSCRIPTION_KEY
    in the environment. Returns a DataFrame indexed by tz-aware hourly interval start
    with a single ``load`` column (MW).
    """
    raw = _ercot_public_api().hit_ercot_api(
        "/np6-345-cd/act_sys_load_by_wzn",
        operatingDayFrom=str(pd.Timestamp(start).date()),
        operatingDayTo=str(pd.Timestamp(end).date()),
        verbose=False,
    )
    index = _hour_ending_to_interval_start(
        raw["OperatingDay"], raw["HourEnding"], raw["DSTFlag"]
    )
    df = pd.DataFrame({"load": raw["Total"].to_numpy()}, index=index).sort_index()
    return df[~df.index.duplicated(keep="first")]


def load_ercot_recent_prices(
    start: str, end: str, location: str = "HB_HOUSTON"
) -> pd.DataFrame:
    """Fetch ERCOT day-ahead hourly settlement point prices for `location`, delivery
    days ``start`` through ``end`` INCLUSIVE, from the Public Data API (``np4-190-cd``).

    Same series as `load_ercot_prices` -- verified identical to the cent across three
    clock-change weekends (2026-10-06) -- but current to today, where the yearly
    archive lags ~6 days. Tomorrow's prices appear once the day-ahead market clears,
    around 13:30 Central.

    Returns a DataFrame indexed by tz-aware hourly interval start with a single
    ``price`` column ($/MWh).
    """
    raw = _ercot_public_api().hit_ercot_api(
        "/np4-190-cd/dam_stlmnt_pnt_prices",
        deliveryDateFrom=str(pd.Timestamp(start).date()),
        deliveryDateTo=str(pd.Timestamp(end).date()),
        settlementPoint=location,
        verbose=False,
    )
    index = _hour_ending_to_interval_start(
        raw["DeliveryDate"], raw["HourEnding"], raw["DSTFlag"]
    )
    df = pd.DataFrame(
        {PRICE_COL: raw["SettlementPointPrice"].to_numpy()}, index=index
    ).sort_index()
    return df[~df.index.duplicated(keep="first")]


def lag_columns(df: pd.DataFrame, cols: list[str], hours: int = 24) -> pd.DataFrame:
    """Return a copy of `df` in which each column in `cols` holds the value from
    `hours` earlier; every other column, and the index, is unchanged.

    The live job runs on the morning of day D, when day D's prices are all published
    but its load and temperature are not. Lagging those columns by 24 hours means every
    row pairs a price with exogenous values that were already known, so the model
    trains and predicts on the same footing.

        before                        after lag_columns(df, ["load"], hours=24)
        ts            price  load     ts            price  load
        Mon 00:00     30     50000    Mon 00:00     30     NaN
        Tue 00:00     35     52000    Tue 00:00     35     50000
        Wed 00:00     33     51000    Wed 00:00     33     52000

    The lag is by elapsed time, not by row count: if an hour is missing from the
    index, the rows after it must still receive the value from exactly `hours` before.
    """
    df = df.copy()
    df[cols] = df[cols].shift(freq=pd.Timedelta(hours=hours)).reindex(df.index)
    return df


def load_weather(start: str, end: str, location: str = "houston") -> pd.DataFrame:
    """Fetch hourly temperature for `location` over [start, end) from Open-Meteo's
    free historical archive (ERA5 reanalysis; no API key, full multi-year backfill).

    Returns a DataFrame indexed by tz-aware hourly timestamp with a single
    ``temp_c`` column.

    Open-Meteo's free tier is occasionally flaky (observed: 502s and read timeouts
    on ~1 in 3 calls during development), so this retries a few times before giving up.
    """
    import time

    import requests

    coords = {"houston": (29.76, -95.37)}
    lat, lon = coords[location]
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_ts.strftime("%Y-%m-%d"),
        "end_date": end_ts.strftime("%Y-%m-%d"),
        "hourly": "temperature_2m",
        "timezone": "UTC",
    }
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params=params,
                timeout=30,
            )
            resp.raise_for_status()
            break
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            time.sleep(2 * (attempt + 1))
    else:
        raise last_exc
    hourly = resp.json()["hourly"]

    # Requested in UTC rather than local time: UTC has no DST transitions, so there is
    # no ambiguous/nonexistent local hour to resolve (unlike America/Chicago, where an
    # earlier version of this function collided the nonexistent spring-forward hour
    # with its neighbour and silently dropped the ambiguous fall-back hour).
    idx = pd.to_datetime(hourly["time"]).tz_localize("UTC")
    df = pd.DataFrame({"temp_c": hourly["temperature_2m"]}, index=idx)
    # Parsed in UTC to sidestep DST ambiguity (see above), but converted back to
    # Central time before returning: joining a UTC-indexed frame onto the
    # Central-time price/load frame would otherwise silently relabel the whole
    # combined index as UTC, breaking any hour-of-day logic downstream
    # (e.g. scripts/analyze_misses.py's error-by-hour breakdown) that assumes
    # ERCOT's own local settlement time. Must be the exact same tz name
    # ("US/Central", not the equivalent "America/Chicago") that
    # load_ercot_prices/load_ercot_load use — pandas treats those as distinct tz
    # objects, and .join() silently falls back to UTC when they don't match.
    df = df.tz_convert("US/Central")
    bound_tz = df.index.tz
    return df.loc[start_ts.tz_localize(bound_tz) : end_ts.tz_localize(bound_tz)]


def load_ercot_dataset(
    start: str,
    end: str,
    location: str = "HB_HOUSTON",
    with_load: bool = True,
    with_weather: bool = False,
) -> pd.DataFrame:
    """Assemble the modelling frame: day-ahead hub price + optional load + weather.

    Joins each series onto the price index (left join on the hourly timestamp).
    Renewables generation is intentionally absent — see the module docstring for why
    it is not historically retrievable through gridstatus 0.36.
    """
    df = load_ercot_prices(start, end, location=location)
    if with_load:
        df = df.join(load_ercot_load(start, end), how="left")
    if with_weather:
        df = df.join(load_weather(start, end), how="left")
    return df
