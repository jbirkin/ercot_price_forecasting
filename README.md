# live-data

Output of the `daily-forecast` GitHub Actions job. This branch holds no code and
shares no history with `master`; it exists so that a commit per day from the job does
not bury the project's own commit history.

- `latest/` -- the most recent forecast and its metadata.
- `forecasts/<day>.csv`, `forecasts/<day>.json` -- one pair per forecast day, named for
  the day being forecast. Each was written before ERCOT published that day's prices.

The code that writes these files is on `master`: `.github/workflows/daily_forecast.yml`,
`scripts/refresh_data.py` and `scripts/forecast_next_day.py`.
