"""Phase 5: Plotly Dash dashboard over the backtest results and live forecasts.

Two tabs, deliberately kept separate because they are different kinds of thing:

  Backtest & Diagnosis  a fixed, already-computed analysis of 2024-2025 that never
                        changes -- leaderboard, miss diagnosis, dispatch revenue.
  Live Forecast         next-day predictions, refreshed weekly by a scheduled job.

Everything here READS from `results/`; nothing in this file fits a model or pulls
data. That separation is the point: the dashboard must stay cheap enough to serve on
a free tier, so all real compute happens ahead of time in a scheduled job.

    python -m scripts.dashboard              # http://127.0.0.1:8050
    python -m scripts.dashboard --port 8060
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html

from scripts.analyze_misses import error_by_hour, timing_of_spike_misses

RESULTS = Path("results")

# Which model the diagnosis panels dissect. The leaderboard shows all six; the
# miss diagnosis is about one model's failure modes at a time.
DIAGNOSIS_MODEL = "torch_lstm"
SPIKE_QUANTILE = 0.95

# Display name for each leaderboard metric. Deliberately does NOT record which
# direction is "better" -- see best_model_per_metric.
METRICS = [
    ("mae", "MAE"),
    ("rmse", "RMSE"),
    ("dispatch_capture_ratio", "Capture Ratio"),
]

BG = "#f5f6f8"
CARD_BG = "#ffffff"
BORDER = "#dfe1e6"
TEXT = "#16181d"
MUTED = "#6b7280"
# Chart series colours come from a validated categorical palette (CVD delta-E 24.7
# between the two, well clear of the >=8 target). The UI accent is the same blue so
# the chrome and the marks agree.
SERIES_1 = "#2a78d6"
SERIES_2 = "#eb6834"
DE_EMPHASIS = "#b5b4ab"
ACCENT = SERIES_1
ACCENT_TINT = "#e8f0fb"
GRID = "#eceef1"
FONT = "'IBM Plex Sans', system-ui, -apple-system, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, Menlo, monospace"

CARD = {
    "background": CARD_BG,
    "border": f"1px solid {BORDER}",
    "borderRadius": "6px",
    "padding": "24px",
}


def load_leaderboard() -> pd.DataFrame:
    """Read the headline model comparison table produced by scripts.run_models."""
    return pd.read_csv(RESULTS / "model_comparison.csv")


def load_run_meta() -> dict:
    """Read the run's settings so the page can state what produced these numbers."""
    import json

    return json.loads((RESULTS / "run_meta.json").read_text())


def best_model_per_metric(df: pd.DataFrame) -> dict[str, str]:
    """determine which model gets a "best" badge in the leaderboard. Note
    that a larger capture ratio is desired, rather than a smaller one as is
    the case with MAE and RMSE"""
    best_per_metric = {}
    for col, _ in METRICS:
        if col == "dispatch_capture_ratio":
            best = df["model"][df[col].idxmax()]
        else:
            best = df["model"][df[col].idxmin()]
        best_per_metric[col] = best

    return best_per_metric


def _cell(value: str, *, mono: bool = False, bold: bool = False, badge: bool = False):
    style = {
        "padding": "10px 12px 10px 0",
        "borderBottom": "1px solid #f0f1f3",
        "fontSize": "14px",
        "fontFamily": MONO if mono else FONT,
        "fontWeight": "600" if bold else "400",
    }
    children = [value]
    if badge:
        children.append(
            html.Span(
                "best",
                style={
                    "fontSize": "11px",
                    "fontWeight": "600",
                    "color": ACCENT,
                    "background": ACCENT_TINT,
                    "borderRadius": "3px",
                    "padding": "2px 6px",
                    "marginLeft": "8px",
                    "fontFamily": FONT,
                },
            )
        )
    return html.Td(children, style=style)


def leaderboard_table(df: pd.DataFrame) -> html.Table:
    winners = best_model_per_metric(df)

    header_style = {
        "textAlign": "left",
        "fontWeight": "500",
        "color": MUTED,
        "fontSize": "12px",
        "textTransform": "uppercase",
        "letterSpacing": "0.04em",
        "padding": "0 12px 10px 0",
        "borderBottom": f"1px solid #e5e7eb",
    }
    head = html.Thead(
        html.Tr(
            [html.Th("Model", style=header_style)]
            + [html.Th(label, style=header_style) for _, label in METRICS]
        )
    )

    rows = []
    for _, row in df.iterrows():
        model = row["model"]
        is_winner_row = model in winners.values()
        cells = [_cell(model, bold=is_winner_row)]
        for col, _ in METRICS:
            cells.append(
                _cell(
                    (
                        f"{row[col]:.3f}"
                        if col == "dispatch_capture_ratio"
                        else f"{row[col]:.2f}"
                    ),
                    mono=True,
                    badge=winners.get(col) == model,
                )
            )
        style = {"background": "#fbfcfe"} if is_winner_row else {}
        rows.append(html.Tr(cells, style=style))

    return html.Table(
        [head, html.Tbody(rows)],
        style={"width": "100%", "borderCollapse": "collapse"},
    )


def load_predictions(model: str) -> pd.DataFrame:
    """Per-hour actual/prediction for one model, with the error column the
    analyze_misses helpers expect."""
    df = pd.read_parquet(RESULTS / f"predictions_{model}.parquet")
    df["abs_err"] = (df["actual"] - df["prediction"]).abs()
    return df


def emphasised_hours(hourly: pd.DataFrame, threshold=0.5, flat_factor=1.5) -> set[int]:
    """Determine which hours to emphasize in the bar chart. Decision is to
    emphasize the highest-error hours up to a cumulative 50% of the total error
    share. If there is no hour's share greater than 50% above the average, the distribution
    is deemed flat enough that no error should be emphasized."""
    hourly_sorted = hourly.sort_values(
        "share_of_total_error", ascending=False
    ).reset_index()
    if hourly_sorted["share_of_total_error"].max() < flat_factor / len(hourly_sorted):
        return set()
    hourly_sorted["cum_sum_of_total_error"] = (
        hourly_sorted["share_of_total_error"].cumsum().shift(fill_value=0)
    )
    mask = hourly_sorted["cum_sum_of_total_error"] < threshold
    return set(hourly_sorted["hour"][mask])


def error_by_hour_figure(hourly: pd.DataFrame) -> go.Figure:
    """Emphasis bar chart: the hours that carry the error in accent, the rest gray.

    One series, so no legend -- the title names it (see dataviz form rules).
    """
    highlight = emphasised_hours(hourly)
    hours = list(hourly.index)
    shares = hourly["share_of_total_error"] * 100

    fig = go.Figure(
        go.Bar(
            x=hours,
            y=shares,
            marker_color=[SERIES_1 if h in highlight else DE_EMPHASIS for h in hours],
            marker_cornerradius=4,
            hovertemplate="%{x}:00 — %{y:.1f}% of total error<extra></extra>",
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=MUTED, size=11),
        bargap=0.25,
        showlegend=False,
    )
    fig.update_xaxes(
        title_text="Hour of day (Central)",
        title_font_size=12,
        tickmode="array",
        tickvals=[0, 6, 12, 18, 23],
        showgrid=False,
        linecolor=BORDER,
    )
    fig.update_yaxes(
        title_text="% of total error",
        title_font_size=12,
        ticksuffix="%",
        gridcolor=GRID,
        zeroline=False,
    )
    return fig


def spike_miss_figure(timing: dict) -> go.Figure:
    """Blind vs near miss as a horizontal stacked bar.

    Deliberately not a two-slice donut: for a single part-to-whole split a stacked
    bar is read accurately and a pie of two slices is not.
    """
    total = timing["blind_miss"] + timing["near_miss"]
    blind_pct = 100 * timing["blind_miss"] / total
    near_pct = 100 * timing["near_miss"] / total

    fig = go.Figure()
    for label, pct, count, colour in (
        ("Blind miss", blind_pct, timing["blind_miss"], SERIES_2),
        ("Near miss", near_pct, timing["near_miss"], SERIES_1),
    ):
        fig.add_bar(
            y=[""],
            x=[pct],
            name=label,
            orientation="h",
            marker_color=colour,
            text=[f"{label} · {pct:.0f}%"],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#ffffff", size=12),
            hovertemplate=f"{label}: {count:,} spikes ({pct:.1f}%)<extra></extra>",
        )
    fig.update_layout(
        barmode="stack",
        height=96,
        margin=dict(l=8, r=8, t=8, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=MUTED, size=11),
        showlegend=False,
        bargap=0.4,
    )
    fig.update_xaxes(visible=False, range=[0, 100])
    fig.update_yaxes(visible=False)
    return fig


def miss_diagnosis_card() -> html.Div:
    preds = load_predictions(DIAGNOSIS_MODEL)
    hourly = error_by_hour(preds).sort_index()
    timing = timing_of_spike_misses(preds, SPIKE_QUANTILE)

    worst_hour = hourly["share_of_total_error"].idxmax()
    worst_share = hourly["share_of_total_error"].max()

    return html.Div(
        [
            html.Div(
                "Where the Error Lives",
                style={"fontSize": "16px", "fontWeight": "600", "marginBottom": "2px"},
            ),
            html.Div(
                f"{DIAGNOSIS_MODEL} — averages hide everything that matters in this "
                "market, so this asks which hours the error actually sits in",
                style={"fontSize": "13px", "color": MUTED, "marginBottom": "16px"},
            ),
            dcc.Graph(
                figure=error_by_hour_figure(hourly), config={"displayModeBar": False}
            ),
            html.Div(
                [
                    f"Hour {worst_hour} alone carries ",
                    html.Span(
                        f"{worst_share:.1%}",
                        style={"fontFamily": MONO, "fontWeight": "600", "color": TEXT},
                    ),
                    " of total error.",
                ],
                style={"fontSize": "13px", "color": MUTED, "marginTop": "4px"},
            ),
            html.Div(
                "When a spike is missed, is the model close?",
                style={
                    "fontSize": "13px",
                    "fontWeight": "600",
                    "color": MUTED,
                    "margin": "20px 0 4px",
                },
            ),
            dcc.Graph(
                figure=spike_miss_figure(timing), config={"displayModeBar": False}
            ),
            html.Div(
                "A near miss predicted a spike within ±3h; a blind miss predicted "
                "none nearby. MAE cannot tell the two apart, and they are very "
                "different failures for a battery operator.",
                style={"fontSize": "13px", "color": MUTED, "marginTop": "-8px"},
            ),
        ],
        # minWidth 0 lets this shrink below its content's natural width; a flex item
        # otherwise refuses to go narrower than its widest child and overflows the row.
        style={**CARD, "flex": "1", "minWidth": "0"},
    )


def backtest_tab() -> html.Div:
    df = load_leaderboard()
    meta = load_run_meta()

    about = html.Div(
        [
            html.Strong("About this page. "),
            f"A fixed, historical backtest — {meta['n_folds']} walk-forward folds "
            f"over real ERCOT data, {meta['train_days']}-day training window, "
            f"{meta['horizon']}-hour horizon — used to diagnose where and why each "
            "model succeeds or fails. Nothing on this page updates automatically; it "
            "reflects one completed backtest run.",
        ],
        style={
            "background": ACCENT_TINT,
            "border": "1px solid #dbe3f7",
            "borderRadius": "6px",
            "padding": "14px 18px",
            "fontSize": "13px",
            "lineHeight": "1.5",
            "color": "#3c4453",
        },
    )

    leaderboard = html.Div(
        [
            html.Div(
                "Model Leaderboard",
                style={"fontSize": "16px", "fontWeight": "600", "marginBottom": "2px"},
            ),
            html.Div(
                "Every model vs. seasonal-naive — real ERCOT data",
                style={"fontSize": "13px", "color": MUTED, "marginBottom": "16px"},
            ),
            leaderboard_table(df),
        ],
        style={**CARD, "flex": "1", "minWidth": "0"},
    )

    return html.Div(
        [
            about,
            html.Div(
                [leaderboard, miss_diagnosis_card()],
                style={"display": "flex", "gap": "24px", "alignItems": "stretch"},
            ),
        ],
        style={
            "display": "flex",
            "flexDirection": "column",
            "gap": "24px",
            "padding": "32px",
        },
    )


def live_tab() -> html.Div:
    return html.Div(
        "Live forecast tab — not built yet; needs the scheduled weekly job first.",
        style={"padding": "32px", "color": MUTED, "fontSize": "14px"},
    )


def build_app() -> Dash:
    app = Dash(__name__, title="ERCOT Forecast")
    app.layout = html.Div(
        [
            html.Link(
                rel="stylesheet",
                href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap",
            ),
            html.Div(
                html.Div(
                    "ERCOT Forecast",
                    style={"fontWeight": "600", "fontSize": "15px"},
                ),
                style={
                    "height": "64px",
                    "background": CARD_BG,
                    "borderBottom": "1px solid #e5e7eb",
                    "display": "flex",
                    "alignItems": "center",
                    "padding": "0 32px",
                },
            ),
            dcc.Tabs(
                value="backtest",
                children=[
                    dcc.Tab(label="Live Forecast", value="live", children=live_tab()),
                    dcc.Tab(
                        label="Backtest & Diagnosis",
                        value="backtest",
                        children=backtest_tab(),
                    ),
                ],
            ),
        ],
        style={
            "background": BG,
            "minHeight": "100vh",
            "fontFamily": FONT,
            "color": TEXT,
        },
    )
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    build_app().run(port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
