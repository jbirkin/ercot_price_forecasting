"""The dashboard's Live Forecast tab.

Reads the files the daily GitHub Actions job publishes to the `live-data` branch:

    latest/next_day_forecast.csv   tomorrow's forecast, one row per model per hour
    latest/forecast_meta.json      when it ran and what it was trained on
    scores.csv                     one row per model per scored day (src.metrics.score_day)
    actuals.csv                    recent hourly prices
    forecasts/<day>.csv            every past forecast, named for the day it predicts

Locally that branch is checked out as a worktree at ./live-data; set LIVE_DATA_DIR to
read from somewhere else. Everything here tolerates files that do not exist yet, since
the track record starts empty and fills in a day at a time.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from scripts.live_fetch import fetch_live_data
from scripts.dashboard_style import (
    ACCENT_TINT,
    BORDER,
    CARD,
    CHARGE_FILL,
    DE_EMPHASIS,
    DISCHARGE_FILL,
    GRID,
    MONO,
    MUTED,
    NOTE_BORDER,
    NOTE_TEXT,
    SERIES_1,
    SERIES_2,
    SERIES_3,
    SERIES_4,
    TEXT,
)

LIVE = Path(os.environ.get("LIVE_DATA_DIR", "live-data"))
TZ = "US/Central"
DISPATCH_HOURS = 4  # must match src.metrics.score_day's defaults
TRACK_WINDOW = 14

# Fixed colour per model, from the same validated categorical palette as the Backtest
# tab (checked with the dataviz validator on this four-colour set, light surface).
MODELS = {
    "seasonal_naive_24h": ("Seasonal-naive", SERIES_4),
    "ridge": ("Ridge", SERIES_1),
    "gbm": ("Gradient boosting", SERIES_2),
    "torch_lstm": ("LSTM", SERIES_3),
    "ridge_ercot": ("Ridge + ERCOT forecasts", SERIES_1),
    "gbm_ercot": ("Gradient boosting + ERCOT forecasts", SERIES_2),
}
# The *_ercot models share their base model's colour and are drawn dotted, so each
# pair reads as "the same model, with and without ERCOT's forecasts" rather than
# needing two more colours from a palette validated for four.
DOTTED = {"ridge_ercot", "gbm_ercot"}


def _line(model: str, colour: str) -> dict:
    return dict(color=colour, width=2, dash="dot" if model in DOTTED else None)


def _read_long(path: Path) -> pd.DataFrame:
    """A forecast file as a table: Central-time index, one column per model."""
    raw = pd.read_csv(path)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True).dt.tz_convert(TZ)
    return raw.pivot(
        index="timestamp", columns="model", values="prediction"
    ).sort_index()


def load_live(root: Path | None = None) -> dict:
    """Everything the tab needs, with None or an empty frame for anything missing."""
    root = root or fetch_live_data() or LIVE
    out = {"root": root, "forecast": None, "meta": None, "actuals": None}
    if (root / "latest/next_day_forecast.csv").exists():
        out["forecast"] = _read_long(root / "latest/next_day_forecast.csv")
        out["meta"] = json.loads((root / "latest/forecast_meta.json").read_text())
    if (root / "actuals.csv").exists():
        a = pd.read_csv(root / "actuals.csv")
        a.index = pd.to_datetime(a.pop("timestamp"), utc=True).dt.tz_convert(TZ)
        out["actuals"] = a["price"]
    cols = ["day", "model", "mae", "revenue", "best_revenue"]
    scores = (
        pd.read_csv(root / "scores.csv", dtype={"day": str})
        if (root / "scores.csv").exists()
        else None
    )
    out["scores"] = (
        scores if scores is not None and len(scores) else pd.DataFrame(columns=cols)
    )
    return out


def dispatch_hours(
    prediction: np.ndarray, hours: int = DISPATCH_HOURS
) -> tuple[list[int], list[int]]:
    """Positions of the hours the battery charges and discharges in, given a forecast.
    Mirrors src.metrics._daily_dispatch_revenue so the shading matches the revenue."""
    order = np.argsort(prediction)
    return sorted(order[:hours].tolist()), sorted(order[-hours:].tolist())


def track_record(scores: pd.DataFrame, window: int = TRACK_WINDOW) -> pd.DataFrame:
    """Summarise each model over the most recent `window` scored days.

    `scores` has one row per model per day: day, model, mae, revenue, best_revenue.
    Returns one row per model, indexed by model, with columns

        days          how many of those days the model was scored on
        revenue       total battery revenue over them
        best_revenue  total perfect-foresight revenue over the same days
        captured      revenue / best_revenue
        mae           mean daily MAE

    `captured` is the ratio of the two totals, not the average of each day's ratio:
    a day when little money was available should count for little.
    """
    days_kept = sorted(scores["day"].unique())[-window:]
    recent = scores[scores["day"].isin(days_kept)]

    days = recent.groupby("model")["day"].nunique()
    revenue = recent.groupby("model")["revenue"].sum()
    best_revenue = recent.groupby("model")["best_revenue"].sum()
    captured = revenue / best_revenue
    mae = recent.groupby("model")["mae"].mean()

    return pd.DataFrame(
        {
            "days": days,
            "revenue": revenue,
            "best_revenue": best_revenue,
            "captured": captured,
            "mae": mae,
        }
    )


# --- figures --------------------------------------------------------------------


def _style(fig: go.Figure, height: int, y_title: str) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=MUTED, size=11),
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font_size=11
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(
        title_text=y_title,
        title_font_size=12,
        tickprefix="$",
        tickformat=",.0f",
        gridcolor=GRID,
        zeroline=False,
    )
    return fig


def forecast_figure(forecast: pd.DataFrame) -> go.Figure:
    """Tomorrow's 24 hourly prices, one line per model."""
    fig = go.Figure()
    for model, (label, colour) in MODELS.items():
        if model in forecast.columns:
            fig.add_scatter(
                x=forecast.index,
                y=forecast[model],
                name=label,
                mode="lines",
                line=_line(model, colour),
                hovertemplate=label + ": $%{y:,.1f}<extra></extra>",
            )
    fig.update_xaxes(tickformat="%H:%M", dtick=3 * 3600 * 1000)
    return _style(fig, 320, "Price ($/MWh)")


def scored_day_figure(
    actual: pd.Series, prediction: pd.Series, model: str
) -> go.Figure:
    """One model's forecast against what happened, with the hours its battery chose."""
    label, colour = MODELS.get(model, (model, SERIES_1))
    fig = go.Figure()
    charge, discharge = dispatch_hours(prediction.to_numpy())
    half = pd.Timedelta(minutes=30)
    for hours, fill, name in (
        (charge, CHARGE_FILL, "Charge"),
        (discharge, DISCHARGE_FILL, "Discharge"),
    ):
        for i in hours:
            fig.add_vrect(
                x0=prediction.index[i] - half,
                x1=prediction.index[i] + half,
                fillcolor=fill,
                line_width=0,
                layer="below",
            )
        # One legend entry per band colour, so the shading is never colour-alone.
        fig.add_scatter(
            x=[prediction.index[0]],
            y=[None],
            mode="markers",
            name=f"{name} hours",
            marker=dict(symbol="square", size=11, color=fill),
        )
    fig.add_scatter(
        x=actual.index,
        y=actual,
        name="Actual",
        mode="lines",
        line=dict(color=TEXT, width=2),
        hovertemplate="Actual: $%{y:,.1f}<extra></extra>",
    )
    fig.add_scatter(
        x=prediction.index,
        y=prediction,
        name=f"{label} forecast",
        mode="lines",
        line=dict(color=colour, width=2, dash="dash"),
        hovertemplate=label + ": $%{y:,.1f}<extra></extra>",
    )
    fig.update_xaxes(type="date", tickformat="%H:%M", dtick=3 * 3600 * 1000)
    return _style(fig, 300, "Price ($/MWh)")


def cumulative_captured_figure(scores: pd.DataFrame) -> go.Figure:
    """Share of perfect-foresight revenue each model has captured so far.

    Each point is the model's revenue to date divided by perfect foresight's over the
    same days, so a model added later is on the same scale from its first day instead
    of starting a dollar running total far below the others. The legend gives each
    model's day count, because a line only a few days long can still swing a lot.
    """
    fig = go.Figure()
    days = sorted(scores["day"].unique())
    fig.add_scatter(
        x=[_day_label(d) for d in days],
        y=[1.0] * len(days),
        name="Perfect foresight",
        mode="lines",
        line=dict(color=DE_EMPHASIS, width=2, dash="dash"),
        hovertemplate="Perfect foresight: 100%<extra></extra>",
    )
    for model, (label, colour) in MODELS.items():
        m = scores[scores["model"] == model].set_index("day").sort_index()
        if len(m):
            captured = m["revenue"].cumsum() / m["best_revenue"].cumsum()
            name = f"{label} ({len(m)} days)"
            fig.add_scatter(
                x=[_day_label(d) for d in captured.index],
                y=captured,
                name=name,
                mode="lines+markers",
                line=_line(model, colour),
                marker=dict(size=7),
                hovertemplate=label + ": %{y:.1%}<extra></extra>",
            )
    fig.update_xaxes(type="category", categoryorder="array",
                     categoryarray=[_day_label(d) for d in days])
    _style(fig, 260, "Captured so far")
    fig.update_yaxes(tickprefix="", tickformat=".0%")
    return fig


# --- layout ---------------------------------------------------------------------


def _title(text: str, sub: str) -> list:
    return [
        html.Div(
            text, style={"fontSize": "16px", "fontWeight": "600", "marginBottom": "2px"}
        ),
        html.Div(
            sub, style={"fontSize": "13px", "color": MUTED, "marginBottom": "16px"}
        ),
    ]


def _fact(label: str, value: str, note: str) -> html.Div:
    return html.Div(
        [
            html.Div(label, style={"fontSize": "12px", "color": MUTED}),
            html.Div(
                value,
                style={"fontFamily": MONO, "fontSize": "17px", "fontWeight": "500"},
            ),
            html.Div(note, style={"fontSize": "12px", "color": MUTED}),
        ]
    )


def status_strip(meta: dict, scores: pd.DataFrame) -> html.Div:
    made = pd.Timestamp(meta["generated_at"]).tz_convert(TZ)
    start = pd.Timestamp(meta["forecast_start"])
    # The day-ahead market for the forecast day closes at 10:00 the morning before.
    close = (start - pd.Timedelta(days=1)).normalize() + pd.Timedelta(hours=10)
    timing = (
        "before the 10:00 market close"
        if made < close
        else "after the 10:00 market close"
    )
    last_scored = scores["day"].max() if len(scores) else None
    return html.Div(
        [
            _fact("Forecast for", f"{start:%a %-d %b %Y}", "24 hourly prices"),
            _fact("Made", f"{made:%-d %b, %H:%M} CT", timing),
            _fact(
                "Data through",
                f"{pd.Timestamp(meta['data_ends']):%-d %b, %H:%M}",
                "load and temperature lagged 24h",
            ),
            _fact(
                "Latest scored day",
                _day_label(last_scored) if last_scored else "none yet",
                "a forecast is scored the morning after its day",
            ),
        ],
        style={
            **CARD,
            "display": "flex",
            "gap": "48px",
            "flexWrap": "wrap",
            "padding": "16px 24px",
        },
    )


def _day_label(day: str) -> str:
    """'2026-10-07' as 'Wed 7 Oct', matching the status strip."""
    return f"{pd.Timestamp(day):%a %-d %b}"


def scored_days(scores: pd.DataFrame) -> list[str]:
    return sorted(scores["day"].unique())


def scored_day_panel(data: dict, model: str) -> list:
    """Headline and chart for one model on the latest scored day."""
    scores = data["scores"]
    days = scored_days(scores)
    if not days:
        return [
            html.Div(
                "No forecast has been scored yet. The first appears the morning "
                "after the first forecast day.",
                style={"color": MUTED, "fontSize": "13px"},
            )
        ]
    day = days[-1]
    row = scores[(scores["day"] == day) & (scores["model"] == model)]
    path = data["root"] / "forecasts" / f"{day}.csv"
    if row.empty or not path.exists() or data["actuals"] is None:
        return [
            html.Div(
                f"{MODELS.get(model, (model,))[0]} has no scored forecast for {day}.",
                style={"color": MUTED, "fontSize": "13px"},
            )
        ]
    prediction = _read_long(path)[model]
    actual = data["actuals"].reindex(prediction.index)
    r = row.iloc[0]
    share = r["revenue"] / r["best_revenue"] if r["best_revenue"] else float("nan")
    return [
        html.Div(
            [
                html.Span(
                    f"${r['revenue']:,.0f}",
                    style={"fontFamily": MONO, "fontSize": "22px", "fontWeight": "500"},
                ),
                html.Span(
                    f"  earned of a possible ${r['best_revenue']:,.0f} ({share:.1%}) on {_day_label(day)}",
                    style={"fontSize": "13px", "color": MUTED},
                ),
            ],
            style={"marginBottom": "8px"},
        ),
        dcc.Graph(
            figure=scored_day_figure(actual, prediction, model),
            config={"displayModeBar": False},
        ),
    ]


def track_record_table(scores: pd.DataFrame) -> html.Table:
    record = track_record(scores)
    latest = scores[scores["day"] == scores["day"].max()].set_index("model")
    head = [
        "Model",
        _day_label(scores["day"].max()),
        f"Last {TRACK_WINDOW} days",
        "Captured",
        "MAE",
    ]
    cell = {
        "padding": "8px",
        "borderBottom": f"1px solid {GRID}",
        "textAlign": "right",
        "fontFamily": MONO,
        "fontSize": "13px",
    }
    name = {**cell, "textAlign": "left", "fontFamily": "inherit"}

    def tr(label, colour, values):
        dot = html.Span(
            style={
                "display": "inline-block",
                "width": "8px",
                "height": "8px",
                "borderRadius": "50%",
                "background": colour,
                "marginRight": "8px",
            }
        )
        return html.Tr(
            [html.Td([dot, label], style=name)]
            + [html.Td(v, style=cell) for v in values]
        )

    # A model added later has fewer scored days than the rest. Its totals would cover a
    # different, shorter stretch, so they're left blank until it has the full window
    # rather than shown beside totals they can't be compared with.
    full_days = record["days"].max()
    any_model = record.loc[record["days"].idxmax()]
    rows = [
        tr(
            "Perfect foresight",
            DE_EMPHASIS,
            [
                f"${latest['best_revenue'].iloc[0]:,.0f}",
                f"${any_model['best_revenue']:,.0f}",
                "100.0%",
                "0.0",
            ],
        )
    ]
    for model, (label, colour) in MODELS.items():
        if model in record.index:
            r = record.loc[model]
            today = (
                f"${latest.loc[model, 'revenue']:,.0f}"
                if model in latest.index
                else "-"
            )
            if r["days"] < full_days:
                totals = ["-", "-", "-"]
            else:
                totals = [
                    f"${r['revenue']:,.0f}",
                    f"{r['captured']:.1%}",
                    f"{r['mae']:.1f}",
                ]
            rows.append(tr(label, colour, [today, *totals]))
    th = {
        **cell,
        "fontFamily": "inherit",
        "fontSize": "12px",
        "color": MUTED,
        "fontWeight": "500",
    }
    return html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th(h, style={**th, "textAlign": "left"} if i == 0 else th)
                        for i, h in enumerate(head)
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        style={"borderCollapse": "collapse", "width": "100%", "marginBottom": "16px"},
    )


def live_tab(data: dict) -> html.Div:
    if data["forecast"] is None:
        return html.Div(
            f"No live forecast found in {data['root']}/. Check out the live-data branch there "
            "(git worktree add live-data live-data) or set LIVE_DATA_DIR.",
            style={"padding": "32px", "color": MUTED, "fontSize": "14px"},
        )
    scores = data["scores"]
    models = [m for m in MODELS if m in data["forecast"].columns]
    about = html.Div(
        [
            html.Strong("About this page. "),
            "Every day a scheduled job retrains each model on the last 90 days and "
            "forecasts tomorrow's day-ahead prices. GitHub often starts the job hours "
            "late, after that market closes at 10:00 Central, so the line below says "
            "which side of the close each forecast fell. No forecast ever sees the "
            "prices it predicts. Each is scored once ERCOT publishes the real prices.",
        ],
        style={
            "background": ACCENT_TINT,
            "border": f"1px solid {NOTE_BORDER}",
            "borderRadius": "6px",
            "padding": "12px 16px",
            "fontSize": "13px",
            "color": NOTE_TEXT,
        },
    )
    forecast_card = html.Div(
        _title(
            "Tomorrow's forecast, by model",
            "Each model retrained this morning on the last 90 days",
        )
        + [
            dcc.Graph(
                figure=forecast_figure(data["forecast"]),
                config={"displayModeBar": False},
            )
        ],
        style=CARD,
    )
    day_card = html.Div(
        _title(
            "Latest scored day: what the battery did",
            f"The battery charges in the model's {DISPATCH_HOURS} cheapest forecast hours "
            f"and discharges in its {DISPATCH_HOURS} dearest",
        )
        + [
            dcc.Dropdown(
                id="live-model",
                clearable=False,
                value=models[0],
                options=[{"label": MODELS[m][0], "value": m} for m in models],
                style={"maxWidth": "260px", "marginBottom": "12px", "fontSize": "13px"},
            ),
            html.Div(id="live-day-panel", children=scored_day_panel(data, models[0])),
        ],
        style={**CARD, "flex": "1 1 420px", "minWidth": "0"},
    )
    if len(scores):
        record_body = [
            track_record_table(scores),
            dcc.Graph(
                figure=cumulative_captured_figure(scores),
                config={"displayModeBar": False},
            ),
        ]
    else:
        record_body = [
            html.Div(
                "Fills in a day at a time from the first scored forecast.",
                style={"color": MUTED, "fontSize": "13px"},
            )
        ]
    record_card = html.Div(
        _title(
            "Track record: battery revenue",
            f"Per MW of battery, one {DISPATCH_HOURS}-hour cycle a day, 90% efficiency, "
            "settled at actual prices",
        )
        + record_body,
        style={**CARD, "flex": "1 1 420px", "minWidth": "0"},
    )
    return html.Div(
        [
            about,
            status_strip(data["meta"], scores),
            forecast_card,
            html.Div(
                [day_card, record_card],
                style={"display": "flex", "gap": "24px", "flexWrap": "wrap"},
            ),
        ],
        style={
            "display": "flex",
            "flexDirection": "column",
            "gap": "24px",
            "padding": "32px",
            "maxWidth": "1800px",
            "margin": "0 auto",
        },
    )


def register_live_callbacks(app, data: dict) -> None:
    if data["forecast"] is None:
        return

    @app.callback(Output("live-day-panel", "children"), Input("live-model", "value"))
    def _redraw_day(model):  # noqa: ANN001
        return scored_day_panel(data, model)
