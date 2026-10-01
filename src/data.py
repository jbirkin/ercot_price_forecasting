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

import warnings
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


def _open_meteo_hourly(
    host: str, variable: str, start: str, end: str, location: str = "houston"
) -> pd.Series:
    """Fetch one hourly variable from an Open-Meteo endpoint, indexed in US/Central.

    Shared by load_weather and load_weather_forecast, which differ only in which host
    and variable they ask for. The timezone handling below fixed three separate silent
    bugs and is the reason this is one function rather than two copies.

    Open-Meteo's free tier is occasionally flaky (observed: 502s and read timeouts on
    ~1 in 3 calls during development), so this retries a few times before giving up.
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
        "hourly": variable,
        "timezone": "UTC",
    }
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(host, params=params, timeout=60)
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
    # earlier version collided the nonexistent spring-forward hour with its neighbour
    # and silently dropped the ambiguous fall-back hour).
    idx = pd.to_datetime(hourly["time"]).tz_localize("UTC")
    s = pd.Series(hourly[variable], index=idx, name=variable)
    # Converted back to Central before returning: joining a UTC-indexed frame onto the
    # Central-time price/load frame would silently relabel the whole combined index as
    # UTC, breaking hour-of-day logic downstream. Must be the exact same tz name
    # ("US/Central", not the equivalent "America/Chicago") the ERCOT loaders use --
    # pandas treats those as distinct objects and .join() then falls back to UTC.
    s = s.tz_convert("US/Central")
    bound_tz = s.index.tz
    return s.loc[start_ts.tz_localize(bound_tz) : end_ts.tz_localize(bound_tz)]


def load_weather(start: str, end: str, location: str = "houston") -> pd.DataFrame:
    """Observed hourly temperature (ERA5 reanalysis) as a ``temp_c`` column.

    This is what the weather actually did, known only after the fact.
    """
    s = _open_meteo_hourly(
        "https://archive-api.open-meteo.com/v1/archive",
        "temperature_2m",
        start,
        end,
        location,
    )
    return s.rename("temp_c").to_frame()


# TODO(human): implement fill_missing_forecast.
#
# `forecast` is the day-ahead vintage series (what was predicted for each hour, from
# the model run ~24h earlier); `actual` is the observed temperature for the same
# hours. The vintage archive begins around 2024-01-19, so the first ~444 hours of a
# 2024-2025 pull come back NaN, and those NaNs would produce a NaN training loss.
#
# The decision that matters is WHICH NaNs to fill. The leading block is a known,
# explained gap: the archive simply does not go back that far, it sits entirely
# inside the earliest training windows, and no forecast horizon touches it. Filling
# it with observed values imports a little optimism into 3% of folds' training data,
# which we have accepted deliberately.
#
# A NaN appearing in the MIDDLE of the series is a different animal -- a dropped API
# response, a bad request, a provider outage. Filling that one the same way would
# silently substitute perfect foresight into the middle of the record with nothing to
# show for it, which is the failure mode this whole project keeps getting bitten by.
# Consider whether this function should treat the two cases identically, and what it
# should do about the second if not.
def fill_missing_forecast(forecast: pd.Series, actual: pd.Series) -> pd.Series:
    forecast = forecast.copy()
    # If the beginning of the series has NaNs, fill with the actual data
    if forecast.isna().iloc[0]:
        starting_nans = range(0, forecast.index.get_loc(forecast.first_valid_index()))
        forecast.iloc[starting_nans] = actual.iloc[starting_nans]
    # Check for NaNs in the middle and warn if necessary
    middle_nans = forecast[forecast.first_valid_index() :].isna()
    if middle_nans.sum() > 0:
        message = (
            f"{middle_nans.sum()} NaNs found in the middle of forecast, starting "
            f"at {middle_nans.idxmax()}."
        )
        warnings.warn(message=message, stacklevel=2)
        forecast[middle_nans] = actual[middle_nans]

    return forecast


def load_weather_forecast(
    start: str, end: str, location: str = "houston"
) -> pd.DataFrame:
    """The day-ahead forecast vintage as a ``temp_c_fc`` column.

    This is what the weather was *predicted* to do, from the model run roughly 24
    hours earlier -- so it was genuinely available at a day-ahead forecast origin,
    unlike ``temp_c``, which is only known afterwards. That distinction is the whole
    point: a model trained on observed temperature learns from information it will
    never have in production.

    Makes two calls to Open-Meteo, the second only to fill the leading gap where the
    vintage archive does not reach back far enough (see fill_missing_forecast).
    """
    fc = _open_meteo_hourly(
        "https://previous-runs-api.open-meteo.com/v1/forecast",
        "temperature_2m_previous_day1",
        start,
        end,
        location,
    )
    if fc.isna().any():
        observed = _open_meteo_hourly(
            "https://archive-api.open-meteo.com/v1/archive",
            "temperature_2m",
            start,
            end,
            location,
        )
        fc = fill_missing_forecast(fc, observed)
    return fc.rename("temp_c_fc").to_frame()


def load_ercot_dataset(
    start: str,
    end: str,
    location: str = "HB_HOUSTON",
    with_load: bool = True,
    with_weather: bool = False,
    with_weather_forecast: bool = False,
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
    if with_weather_forecast:
        df = df.join(load_weather_forecast(start, end), how="left")
    return df
