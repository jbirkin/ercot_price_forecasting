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
    hour = hour_ending.astype(str).str.split(":").str[0].astype(int) - 1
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
    api = ErcotAPI()
    # Every request gridstatus makes (hit_ercot_api, archive listings, downloads)
    # goes through make_api_call, so wrapping it here covers them all.
    api.make_api_call = with_retries(api.make_api_call)
    return api


# Seconds to wait before the second and third tries. On 2026-11-27 the live job's
# first request got a 403 and the whole run stopped; the next day's run, with the
# same credentials, worked. On 2026-11-30 Open-Meteo stopped responding and three tries
# a few seconds apart all failed. Retrying over a few minutes rides out both.
RETRY_WAITS = (120, 300)
_RETRY_STATUSES = {403, 429, 500, 502, 503, 504}


def with_retries(call, waits=RETRY_WAITS, sleep=None, name="ERCOT API"):
    """Return ``call`` wrapped so a failed request is tried again after each wait
    in ``waits``. Retries connection errors, timeouts, and the HTTP statuses in
    ``_RETRY_STATUSES``; any other error (a 404, say) is raised at once, because
    asking again won't change the answer. ``name`` labels the service in the log."""
    import time

    import requests

    sleep = sleep or time.sleep

    def wrapped(*args, **kwargs):
        for wait in (*waits, None):
            try:
                return call(*args, **kwargs)
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,  # dropped mid-response
            ) as exc:
                error = exc
            except requests.HTTPError as exc:
                status = getattr(exc.response, "status_code", None)
                if status not in _RETRY_STATUSES:
                    raise
                error = exc
            if wait is None:
                raise error
            print(f"{name} request failed ({error}); retrying in {wait}s", flush=True)
            sleep(wait)

    return wrapped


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


def last_posting_before_deadline(
    post_times: pd.Series, forecast_day: pd.Timestamp, deadline_hour: int = 10
) -> pd.Timestamp:
    """Return the latest posting time strictly before ``deadline_hour``:00 on the
    day before ``forecast_day``. Times are naive US/Central, as ERCOT gives them."""
    deadline = (
        forecast_day.normalize()
        - pd.Timedelta(days=1)
        + pd.Timedelta(hours=deadline_hour)
    )
    eligible = post_times[post_times < deadline]
    if eligible.empty:
        raise ValueError(f"no posting before {deadline}")
    return eligible.max()


FORECAST_REPORTS = {
    "load_fc": {"date": "DeliveryDate", "hour": "HourEnding", "value": "SystemTotal"},
    "wind_fc": {
        "date": "DELIVERY_DATE",
        "hour": "HOUR_ENDING",
        "value": "STWPF_SYSTEM_WIDE",
    },
    "solar_fc": {
        "date": "DELIVERY_DATE",
        "hour": "HOUR_ENDING",
        "value": "STPPF_SYSTEM_WIDE",
    },
}


def forecast_day_from_posting(
    raw: pd.DataFrame, report: str, forecast_day: pd.Timestamp
) -> pd.Series:
    """From one archived posting of an ERCOT forecast report, return its hourly
    forecast for ``forecast_day``, indexed by tz-aware interval start."""
    cols = FORECAST_REPORTS[report]
    if report == "load_fc":
        raw = raw[raw["InUseFlag"] == "Y"]
    dates = pd.to_datetime(raw[cols["date"]], format=r"%m/%d/%Y")
    day = raw[dates == forecast_day.normalize()]
    hours = day[cols["hour"]].astype(str).str.split(":").str[0].astype(int)
    midnight = forecast_day.normalize()
    start = midnight.tz_localize("US/Central")
    end = (midnight + pd.Timedelta(days=1)).tz_localize("US/Central")
    if end - start == pd.Timedelta(hours=23) and 2 not in hours.values:
        hours = hours.replace(3, 2)
    index = _hour_ending_to_interval_start(
        day[cols["date"]], hours, day["DSTFlag"] == "Y"
    )
    if not index.is_unique:
        raise ValueError(
            f"{report}: more than one row for some hour on {forecast_day:%Y-%m-%d}"
        )
    return pd.Series(
        day[cols["value"]].to_numpy(), index=index, name=report
    ).sort_index()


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


# --- ERCOT website: the fallback for days the Public Data API is missing ----------
#
# The API sometimes never publishes a day (no load for 2026-10-30; 2026-11-02's
# day-ahead prices were still absent the next morning) while ERCOT's website has it.
# The website copies are the same reports: equal to the API to the cent and to the
# MW where both exist (checked 2026-11-02 on 2026-10-29 load and 2026-11-01 prices,
# a 25-hour day). So filling from them does not mix load sources.


def load_ercot_website_prices(
    day: pd.Timestamp, location: str = "HB_HOUSTON"
) -> pd.DataFrame:
    """Day-ahead hourly prices for one delivery `day` at trading hub `location`, from
    ERCOT's website document archive via gridstatus. Same shape as
    `load_ercot_recent_prices`. The archive is searched by publish date, so only
    recent days can be reached."""
    import gridstatus

    raw = gridstatus.Ercot().get_spp(
        date=day.strftime("%Y-%m-%d"),
        market="DAY_AHEAD_HOURLY",
        location_type="Trading Hub",
    )
    raw = raw[raw["Location"] == location]
    if raw.empty:
        raise ValueError(f"no website prices for {location} on {day:%Y-%m-%d}")
    index = pd.DatetimeIndex(raw["Interval Start"]).tz_convert("US/Central")
    return pd.DataFrame({PRICE_COL: raw["SPP"].to_numpy()}, index=index).sort_index()


def load_ercot_website_load(day: pd.Timestamp) -> pd.DataFrame:
    """Actual system-wide hourly load for one past operating `day`, from ERCOT's
    website via gridstatus. Same shape as `load_ercot_actual_load`. gridstatus serves
    only the last 14 days this way, hence the store in `fill_missing_days`."""
    import gridstatus

    raw = gridstatus.Ercot().get_load(date=day.strftime("%Y-%m-%d"))
    index = pd.DatetimeIndex(raw["Interval Start"]).tz_convert("US/Central")
    return pd.DataFrame({"load": raw["Load"].to_numpy()}, index=index).sort_index()


def _local_day_bounds(
    start: str, end: str, tz: str
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Midnight at the start of `start` and midnight after `end`, in `tz`."""
    first = pd.Timestamp(start).tz_localize(tz)
    stop = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(tz)
    return first, stop


def missing_days(
    df: pd.DataFrame, start: str, end: str, tz: str = "US/Central"
) -> list[pd.Timestamp]:
    """Return the local days ``start`` through ``end`` INCLUSIVE (as naive midnights)
    on which `df` lacks at least one hour. Clock changes count correctly: a 25-hour
    day needs all 25 rows, a 23-hour day only 23."""
    first, stop = _local_day_bounds(start, end, tz)
    expected = pd.date_range(first, stop, freq="h", inclusive="left")
    gaps = expected.difference(df.index)
    return sorted({ts.normalize().tz_localize(None) for ts in gaps})


def fill_missing_days(
    df: pd.DataFrame,
    start: str,
    end: str,
    fetch_day,
    store=None,
    tz: str = "US/Central",
) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Fill the days `missing_days` finds in `df` with ``fetch_day(day)``.

    `store`, if given, is a CSV path that keeps every row ever fetched this way. It is
    read first, so a day the API never publishes is still available after the website
    stops serving it. A fetch that fails is reported and skipped: the caller's own
    missing-value check then stops the run.

    Returns the filled frame and the days that were fetched in this call.
    """
    import pathlib

    first, stop = _local_day_bounds(start, end, tz)
    kept = pd.DataFrame(columns=df.columns)
    if store is not None and pathlib.Path(store).exists():
        kept = pd.read_csv(store, index_col=0)
        kept.index = pd.to_datetime(kept.index, utc=True).tz_convert(tz)
        in_range = kept.loc[(kept.index >= first) & (kept.index < stop)]
        df = df.combine_first(in_range)

    fetched, days = [], []
    for day in missing_days(df, start, end, tz):
        try:
            fetched.append(fetch_day(day))
            days.append(day)
        except Exception as err:
            print(
                f"website fallback failed for {day:%Y-%m-%d}: {type(err).__name__}: {err}"
            )

    if fetched:
        new = pd.concat(fetched)
        df = df.combine_first(new)
        if store is not None:
            store = pathlib.Path(store)
            store.parent.mkdir(parents=True, exist_ok=True)
            both = pd.concat([kept, new]) if len(kept) else new
            both[~both.index.duplicated(keep="last")].sort_index().to_csv(store)
    return df, days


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


def fill_unpublished_lag(
    df: pd.DataFrame, cols: list[str], hours: int, today: pd.Timestamp
) -> tuple[pd.DataFrame, int]:
    """Fill the lagged `cols` of rows whose source hour falls on or after `today`
    (naive local midnight) with the value from `hours` earlier still.

    This only happens on the 25-hour day when clocks go back: its last hour, 23:00,
    lagged by 24 elapsed hours lands on 00:00 the same day, whose load is not
    published until the next morning. On every other day no row qualifies.

    Returns the filled copy and the number of rows that were filled.
    """
    lag = pd.Timedelta(hours=hours)
    unpublished = (df.index - lag).normalize().tz_localize(None) >= today
    gaps = unpublished & df[cols].isna().any(axis=1).to_numpy()
    earlier = df[cols].shift(freq=lag).reindex(df.index)
    out = df.copy()
    out.loc[gaps, cols] = out.loc[gaps, cols].fillna(earlier.loc[gaps])
    return out, int(gaps.sum())


def _open_meteo_hourly(
    host: str, variable: str, start: str, end: str, location: str = "houston"
) -> pd.Series:
    """Fetch one hourly variable from an Open-Meteo endpoint, indexed in US/Central.

    Shared by load_weather and load_weather_forecast, which differ only in which host
    and variable they ask for. The timezone handling below fixed three separate silent
    bugs and is the reason this is one function rather than two copies.

    Open-Meteo's free tier is occasionally flaky (observed: 502s and read timeouts on
    ~1 in 3 calls during development), so failed requests are retried (with_retries).
    """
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

    def fetch():
        resp = requests.get(host, params=params, timeout=60)
        resp.raise_for_status()
        return resp

    resp = with_retries(fetch, name="Open-Meteo")()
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


def fill_missing_forecast(forecast: pd.Series, actual: pd.Series) -> pd.Series:
    """Fill gaps in the forecast vintage from observed values, warning on unexpected ones.

    `forecast` is the day-ahead vintage (what was predicted for each hour, from the
    model run ~24h earlier); `actual` is the observed temperature for the same hours.
    NaNs cannot simply be left: they would produce a NaN training loss.

    The leading block is a known gap -- Open-Meteo's previous-runs archive begins
    around 2024-01-19, so a 2024-2025 pull starts with ~444 missing hours. Those sit
    entirely inside the earliest training windows and touch no forecast horizon, so
    they are filled silently; the cost is a little optimism in roughly 3% of folds'
    training data, accepted deliberately.

    A NaN anywhere after that is a different thing -- a dropped response, a bad
    request, a provider outage -- and is filled but warned about. Substituting
    observed temperature means substituting information that would not have existed
    at a real forecast origin, so it should never happen without leaving a trace.
    """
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
