"""Regression tests for load_weather (src/data.py).

This function went through three rounds of silent, non-crashing bugs during
development (see logbook): a DST spring-forward hour that collided with its
neighbour and duplicated a row, a DST fall-back hour that got dropped as NaT, and
a tz-object mismatch ("US/Central" vs "America/Chicago") that made pandas silently
relabel an entire joined DataFrame's index as UTC. None of these raised an
exception — they just produced plausible-looking wrong data. These tests lock the
fixed behaviour down without hitting the real network (which is itself flaky, per
the retry logic in load_weather) by mocking the Open-Meteo response.

_fake_open_meteo_response takes a start_date so each test below can point it at the
specific date its bug needs: 2024-03-09 (spring-forward, bug #1), 2024-11-03
(fall-back, bug #2), or any ordinary date (bug #3, which isn't DST-specific).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.data import load_weather


def _fake_open_meteo_response(start_date="2024-03-09"):
    """A stand-in for requests.get(...).json() covering the spring-forward date.

    Open-Meteo is queried with timezone=UTC (see load_weather), so its response is
    always a clean 24-hours-per-day UTC series with no DST gaps or repeats on the
    provider's side — any duplication or gap has to come from our own tz handling
    of the result, which is exactly what these tests are checking.
    """
    times = pd.date_range(start_date, periods=48, freq="h", tz="UTC")
    resp = MagicMock()
    resp.json.return_value = {
        "hourly": {
            "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
            "temperature_2m": [float(i) for i in range(48)],
        }
    }
    resp.raise_for_status.return_value = None
    return resp


def test_load_weather_survives_dst_spring_forward(monkeypatch):
    start_date = "2024-03-09"
    end_date = "2024-03-10"
    monkeypatch.setattr(
        "requests.get",
        lambda *args, **kwargs: _fake_open_meteo_response(start_date=start_date),
    )

    result = load_weather(start=start_date, end=end_date)
    assert len(result.index) == len(set(result.index))


def test_fall_back_hour_not_dropped(monkeypatch):
    start_date = "2024-11-03"
    end_date = "2024-11-04"
    monkeypatch.setattr(
        "requests.get",
        lambda *args, **kwargs: _fake_open_meteo_response(start_date=start_date),
    )

    result = load_weather(start=start_date, end=end_date)
    num_rows = len(result)
    assert num_rows == 26


def test_tz_correct(monkeypatch):
    start_date = "2024-10-22"
    end_date = "2024-10-23"
    monkeypatch.setattr(
        "requests.get",
        lambda *args, **kwargs: _fake_open_meteo_response(start_date=start_date),
    )

    weather = load_weather(start=start_date, end=end_date)
    prices = pd.DataFrame(
        {"price": [1.0, 2.0]},
        index=pd.date_range(start_date, periods=2, freq="h", tz="US/Central"),
    )

    assert weather.index.tz == prices.index.tz


# --- ERCOT Public API: HourEnding -> interval start ------------------------------
# Inputs mirror the raw API rows exactly (strings for day and hour, bool flag).


def _ercot_day(day: str, hours: list[str], repeated: set[int] = frozenset()):
    """Build the three raw columns for one operating day. `repeated` holds the
    positions whose DSTFlag is True."""
    n = len(hours)
    return (
        pd.Series([day] * n),
        pd.Series(hours),
        pd.Series([i in repeated for i in range(n)]),
    )


def _normal_hours() -> list[str]:
    return [f"{h:02d}:00" for h in range(1, 25)]


def test_hour_ending_is_shifted_back_to_interval_start():
    from src.data import _hour_ending_to_interval_start

    idx = _hour_ending_to_interval_start(*_ercot_day("2025-06-10", _normal_hours()))
    assert len(idx) == 24
    assert idx[0] == pd.Timestamp("2025-06-10 00:00", tz="US/Central")
    # "24:00" is the last hour of the SAME day, not the first hour of the next.
    assert idx[-1] == pd.Timestamp("2025-06-10 23:00", tz="US/Central")
    assert str(idx.tz) == "US/Central"


def test_fall_back_day_yields_25_distinct_consecutive_hours():
    from src.data import _hour_ending_to_interval_start

    hours = _normal_hours()
    hours.insert(2, "02:00")  # 01:00, 02:00, 02:00, 03:00, ...
    idx = _hour_ending_to_interval_start(*_ercot_day("2025-11-02", hours, repeated={2}))
    assert len(idx) == 25 and idx.is_unique
    # In UTC there is no ambiguity, so every step must be exactly one hour.
    assert (idx.tz_convert("UTC").to_series().diff().dropna() == pd.Timedelta("1h")).all()
    # First pass through 01:00 is daylight time (UTC-5); the flagged repeat is standard.
    assert idx[1].utcoffset() == pd.Timedelta(hours=-5)
    assert idx[2].utcoffset() == pd.Timedelta(hours=-6)


def test_spring_forward_day_yields_23_consecutive_hours():
    from src.data import _hour_ending_to_interval_start

    hours = [h for h in _normal_hours() if h != "03:00"]
    idx = _hour_ending_to_interval_start(*_ercot_day("2025-03-09", hours))
    assert len(idx) == 23
    assert (idx.tz_convert("UTC").to_series().diff().dropna() == pd.Timedelta("1h")).all()


def test_recent_prices_are_indexed_by_interval_start_in_time_order(monkeypatch):
    """The API returns rows in no guaranteed order; the fetcher must hand back a
    sorted, de-duplicated hourly series under the project's price column."""
    import src.data
    from src.data import load_ercot_recent_prices

    raw = pd.DataFrame(
        {
            "DeliveryDate": ["2025-06-10"] * 3,
            "HourEnding": ["24:00", "01:00", "02:00"],  # deliberately out of order
            "SettlementPoint": ["HB_HOUSTON"] * 3,
            "SettlementPointPrice": [34.51, 38.91, 32.91],
            "DSTFlag": [False, False, False],
        }
    )
    client = MagicMock()
    client.hit_ercot_api.return_value = raw
    monkeypatch.setattr(src.data, "_ercot_public_api", lambda: client)

    df = load_ercot_recent_prices("2025-06-10", "2025-06-10")

    assert list(df.columns) == ["price"]
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert df.index[0] == pd.Timestamp("2025-06-10 00:00", tz="US/Central")
    assert df["price"].tolist() == [38.91, 32.91, 34.51]
    # The hub filter must reach the API, or every settlement point comes back.
    assert client.hit_ercot_api.call_args.kwargs["settlementPoint"] == "HB_HOUSTON"


# --- lag_columns: what the live job knows on the morning of day D ----------------


def test_lag_columns_moves_only_the_named_columns_by_elapsed_time():
    from src.data import lag_columns

    idx = pd.date_range("2025-06-10", periods=72, freq="h", tz="US/Central")
    df = pd.DataFrame({"price": range(72), "load": range(100, 172)}, index=idx)

    out = lag_columns(df, ["load"], hours=24)

    assert out.index.equals(df.index)
    assert out["price"].tolist() == df["price"].tolist()      # untouched
    assert out["load"].iloc[:24].isna().all()                 # nothing to lag from
    assert out["load"].iloc[24:].tolist() == df["load"].iloc[:48].tolist()
    assert df["load"].notna().all()                           # input not modified


def test_lag_columns_is_by_time_not_by_row_when_an_hour_is_missing():
    from src.data import lag_columns

    idx = pd.date_range("2025-06-10", periods=72, freq="h", tz="US/Central")
    df = pd.DataFrame({"price": 1.0, "load": range(100, 172)}, index=idx)
    gappy = df.drop(idx[5])                                   # one hour never arrived

    out = lag_columns(gappy, ["load"], hours=24)

    # Hour 30 must get hour 6's load (24h earlier), not the row 24 positions back.
    assert out.loc[idx[30], "load"] == df.loc[idx[6], "load"]
    # Hour 29's source (hour 5) is the missing one, so it has no value to take.
    assert pd.isna(out.loc[idx[29], "load"])


def test_fill_unpublished_lag_fills_only_the_fall_back_days_last_hour():
    from src.data import fill_unpublished_lag, lag_columns

    # 2026-11-01 has 25 hours. Load is known through the end of 2026-10-31 only.
    idx = pd.date_range("2026-10-30", "2026-11-02", freq="h", inclusive="left", tz="US/Central")
    df = pd.DataFrame({"price": 1.0, "load": range(len(idx))}, index=idx, dtype=float)
    df.loc[df.index >= pd.Timestamp("2026-11-01", tz="US/Central"), "load"] = float("nan")
    today = pd.Timestamp("2026-11-01")

    lagged = lag_columns(df, ["load"], hours=24)
    out, n = fill_unpublished_lag(lagged, ["load"], 24, today)

    last = pd.Timestamp("2026-11-01 23:00", tz="US/Central")
    assert pd.isna(lagged.loc[last, "load"])                  # the clock-change hole
    assert n == 1
    assert out.loc[last, "load"] == lagged.loc[last - pd.Timedelta(hours=24), "load"]
    assert out.drop(last).equals(lagged.drop(last))           # nothing else touched


# --- fill_missing_days: the website fallback for days the API never published ----


def _hourly(start, end, col, value=1.0):
    idx = pd.date_range(pd.Timestamp(start).tz_localize("US/Central"),
                        (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize("US/Central"),
                        freq="h", inclusive="left")
    return pd.DataFrame({col: value}, index=idx)


def test_missing_days_counts_clock_change_days_correctly():
    from src.data import missing_days

    df = _hourly("2026-10-29", "2026-11-01", "load")              # incl. 25-hour day
    assert missing_days(df, "2026-10-29", "2026-11-01") == []
    gappy = df.drop(df.index[df.index.day == 30])
    gappy = gappy.drop(gappy.index[-1])                           # last hour of 1 Nov
    assert missing_days(gappy, "2026-10-29", "2026-11-01") == [
        pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-01")]


def test_fill_missing_days_fetches_once_then_reads_the_store(tmp_path):
    from src.data import fill_missing_days

    api = _hourly("2026-10-29", "2026-10-31", "load")
    api = api.drop(api.index[api.index.day == 30])
    calls = []

    def website(day):
        calls.append(day)
        return _hourly(day, day, "load", value=2.0)

    store = tmp_path / "load.csv"
    out, days = fill_missing_days(api, "2026-10-29", "2026-10-31", website, store=store)
    assert days == [pd.Timestamp("2026-10-30")]
    assert len(out) == 72 and out.index.is_monotonic_increasing
    assert (out.loc[out.index.day == 30, "load"] == 2.0).all()
    assert (out.loc[out.index.day != 30, "load"] == 1.0).all()   # API rows kept

    # Next run: the website no longer serves the day, but the store has it.
    def gone(day):
        raise RuntimeError("not served")

    again, days = fill_missing_days(api, "2026-10-29", "2026-10-31", gone, store=store)
    assert days == [] and len(calls) == 1
    assert again.equals(out)
    assert str(again.index.tz) == "US/Central"


# --- ERCOT forecast postings -> one forecast day ---------------------------------


def _load_posting() -> pd.DataFrame:
    """A tiny archived load posting: the fall-back day 3 Nov 2024 (25 hours) for an
    in-use model E and an unused model X, plus one row for the next day."""
    hours = [f"{h}:00" for h in range(1, 25)]
    hours.insert(2, "2:00")
    dst = ["Y" if i == 2 else "N" for i in range(25)]
    e = pd.DataFrame(
        {
            "DeliveryDate": "11/03/2024",
            "HourEnding": hours,
            "DSTFlag": dst,
            "SystemTotal": range(25),
            "Model": "E",
            "InUseFlag": "Y",
        }
    )
    x = e.assign(SystemTotal=999, Model="X", InUseFlag="N")
    next_day = e.iloc[[0]].assign(DeliveryDate="11/04/2024", SystemTotal=-1)
    return pd.concat([e, x, next_day], ignore_index=True)


def test_forecast_day_keeps_only_in_use_rows_for_that_day():
    from src.data import forecast_day_from_posting

    s = forecast_day_from_posting(_load_posting(), "load_fc", pd.Timestamp("2024-11-03"))
    assert len(s) == 25 and s.index.is_unique
    assert list(s) == list(range(25))
    assert s.index[0] == pd.Timestamp("2024-11-03 00:00", tz="US/Central")
    assert s.index[2].utcoffset() == pd.Timedelta(hours=-6)


def test_forecast_day_refuses_two_in_use_rows_for_one_hour():
    from src.data import forecast_day_from_posting

    raw = _load_posting()
    raw.loc[raw["Model"] == "X", "InUseFlag"] = "Y"
    with pytest.raises(ValueError):
        forecast_day_from_posting(raw, "load_fc", pd.Timestamp("2024-11-03"))


def test_solar_spring_forward_hour_3_is_read_as_hour_2():
    """On the day the clocks go forward the solar report skips hour 2 and keeps
    hour 3 (seen in every 2024 and 2025 posting checked); wind and load skip 3."""
    from src.data import forecast_day_from_posting

    hours = [h for h in range(1, 25) if h != 2]
    raw = pd.DataFrame(
        {
            "DELIVERY_DATE": "03/10/2024",
            "HOUR_ENDING": hours,
            "STPPF_SYSTEM_WIDE": range(23),
            "DSTFlag": "N",
        }
    )
    s = forecast_day_from_posting(raw, "solar_fc", pd.Timestamp("2024-03-10"))
    assert len(s) == 23 and s.index.is_unique
    assert s.index[1] == pd.Timestamp("2024-03-10 01:00", tz="US/Central")
    assert s.index[2] == pd.Timestamp("2024-03-10 03:00", tz="US/Central")
    assert list(s) == list(range(23))


# --- with_retries: ride out a brief outage at ERCOT's API or Open-Meteo -----------


def _http_error(status):
    import requests

    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} error", response=response)


def test_with_retries_recovers_after_brief_refusals():
    from src.data import with_retries

    outcomes = [_http_error(403), _http_error(503), "data"]
    waits_taken = []

    def call():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert with_retries(call, waits=(120, 300), sleep=waits_taken.append)() == "data"
    assert waits_taken == [120, 300]


def test_with_retries_gives_up_after_the_last_wait():
    import pytest
    import requests

    from src.data import with_retries

    calls = []

    def call():
        calls.append(1)
        raise _http_error(403)

    with pytest.raises(requests.HTTPError):
        with_retries(call, waits=(1, 1), sleep=lambda s: None)()
    assert len(calls) == 3


def test_with_retries_does_not_retry_an_error_that_wont_change():
    import pytest
    import requests

    from src.data import with_retries

    calls = []

    def call():
        calls.append(1)
        raise _http_error(404)

    with pytest.raises(requests.HTTPError):
        with_retries(call, waits=(1, 1), sleep=lambda s: None)()
    assert len(calls) == 1


def test_load_weather_retries_a_timeout_with_the_long_waits(monkeypatch, capsys):
    import requests

    outcomes = [requests.ReadTimeout("timed out"), _http_error(502)]
    waits_taken = []

    def fake_get(*args, **kwargs):
        if outcomes:
            raise outcomes.pop(0)
        return _fake_open_meteo_response(start_date="2024-03-09")

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("time.sleep", waits_taken.append)
    result = load_weather(start="2024-03-09", end="2024-03-11")
    assert len(result) > 0
    assert waits_taken == [120, 300]
    assert "Open-Meteo request failed (timed out); retrying in 120s" in capsys.readouterr().out
