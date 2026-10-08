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
from dash import Dash, Input, Output, dcc, html

from scripts.analyze_misses import error_by_hour, timing_of_spike_misses
from scripts.dashboard_live import live_tab, load_live, register_live_callbacks
from src.metrics import dispatch_backtest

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

from scripts.dashboard_style import (  # noqa: E402  (kept beside the constants it replaced)
    ACCENT,
    ACCENT_TINT,
    BG,
    BORDER,
    CARD,
    CARD_BG,
    DE_EMPHASIS,
    FONT,
    GRID,
    HAIRLINE,
    INDEX_TEMPLATE,
    MONO,
    MUTED,
    NOTE_BORDER,
    NOTE_TEXT,
    SERIES_1,
    SERIES_2,
    SERIES_3,
    TEXT,
    WARN_TEXT,
    WINNER_ROW,
)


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
        "borderBottom": f"1px solid {GRID}",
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
        "borderBottom": f"1px solid {HAIRLINE}",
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
        style = {"background": WINNER_ROW} if is_winner_row else {}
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
                f"{DIAGNOSIS_MODEL} · {preds.index.normalize().nunique()} days, "
                f"{preds.index.min():%Y-%m-%d} to {preds.index.max():%Y-%m-%d} — "
                "every day pooled by hour, so a tall bar is a hour this model fails in "
                "systematically, not one bad evening",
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


def dispatch_by_fold(preds: pd.DataFrame) -> pd.DataFrame:
    """Per-day battery revenue: what the forecast actually earned, and what a
    perfect-foresight oracle would have earned on the same prices.

    Reuses src.metrics.dispatch_backtest per fold rather than reimplementing the
    greedy charge/discharge, so there is one definition of "how the battery trades".
    """
    rows = []
    for fold, g in preds.groupby("fold"):
        d = dispatch_backtest(g["actual"].to_numpy(), g["prediction"].to_numpy())
        rows.append(
            {
                "fold": fold,
                "date": g.index[0],
                "realized": d["realized"],
                "oracle": d["oracle"],
            }
        )
    out = pd.DataFrame(rows).set_index("date").sort_index()
    out["cum_realized"] = out["realized"].cumsum()
    out["cum_oracle"] = out["oracle"].cumsum()
    return out


def dispatch_headline(per_fold: pd.DataFrame) -> list[tuple[str, str]]:
    """Summary stats for the strip beneath the dispatch chart, rendered left to
    right in the order returned.

    The capture ratio is deliberately the ratio of the summed columns, not the mean
    of the per-fold ratios: those give 0.718 and 0.649 respectively, and only the
    first agrees with the leaderboard on the same page.
    """
    realized = ("Realized", f"${per_fold['cum_realized'].iloc[-1]/1000:.1f}k")
    oracle = ("Oracle", f"${per_fold['cum_oracle'].iloc[-1]/1000:.1f}k")
    capture_ratio = (
        "Capture ratio",
        f"{per_fold['cum_realized'].iloc[-1]/per_fold['cum_oracle'].iloc[-1]:.3f}",
    )
    shortfall = (
        "Shortfall",
        f"${(per_fold['cum_oracle'].iloc[-1] - per_fold['cum_realized'].iloc[-1])/1000:.1f}k",
    )

    return [realized, oracle, capture_ratio, shortfall]


def cumulative_dispatch_figure(per_fold: pd.DataFrame) -> go.Figure:
    """Cumulative revenue, realized against the oracle ceiling.

    Emphasis rather than two equal series: realized is the subject, the oracle is
    context for how much was available to capture.
    """
    fig = go.Figure()
    fig.add_scatter(
        x=per_fold.index,
        y=per_fold["cum_oracle"],
        name="Oracle (perfect foresight)",
        mode="lines",
        line=dict(color=DE_EMPHASIS, width=2, dash="dash"),
        hovertemplate="%{x|%b %d %Y}<br>oracle: $%{y:,.0f}<extra></extra>",
    )
    fig.add_scatter(
        x=per_fold.index,
        y=per_fold["cum_realized"],
        name="Realized (from forecast)",
        mode="lines",
        line=dict(color=SERIES_1, width=2),
        hovertemplate="%{x|%b %d %Y}<br>realized: $%{y:,.0f}<extra></extra>",
    )
    fig.update_layout(
        height=260,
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
        title_text="Cumulative revenue ($)",
        title_font_size=12,
        tickprefix="$",
        tickformat=",.0f",
        gridcolor=GRID,
        zeroline=False,
    )
    return fig


def battery_dispatch_card() -> html.Div:
    per_fold = dispatch_by_fold(load_predictions(DIAGNOSIS_MODEL))

    stats = html.Div(
        [
            html.Div(
                [
                    html.Div(label, style={"fontSize": "12px", "color": MUTED}),
                    html.Div(
                        value,
                        style={
                            "fontFamily": MONO,
                            "fontSize": "20px",
                            "fontWeight": "500",
                            "color": TEXT,
                        },
                    ),
                ]
            )
            for label, value in dispatch_headline(per_fold)
        ],
        style={
            "display": "flex",
            "gap": "40px",
            "marginTop": "16px",
            "paddingTop": "16px",
            "borderTop": f"1px solid {BORDER}",
        },
    )

    return html.Div(
        [
            html.Div(
                "Battery Dispatch: Realized vs. Oracle",
                style={"fontSize": "16px", "fontWeight": "600", "marginBottom": "2px"},
            ),
            html.Div(
                f"{DIAGNOSIS_MODEL} · greedy 1-cycle battery, 4 charge and 4 "
                "discharge hours a day at 90% round-trip efficiency — what the "
                "forecast earned against what perfect foresight would have",
                style={"fontSize": "13px", "color": MUTED, "marginBottom": "16px"},
            ),
            dcc.Graph(
                figure=cumulative_dispatch_figure(per_fold),
                config={"displayModeBar": False},
            ),
            stats,
        ],
        style=CARD,
    )


# The three exog variants of torch_lstm, all at identical settings (train_days=90,
# 640 folds, same dates), so differences between them are attributable to the inputs
# rather than the protocol. The 180-day run is deliberately excluded -- its test
# window starts three months later, the confound logged on 2026-09-01.
EXOG_VARIANTS = {
    "price only": RESULTS / "predictions_torch_lstm.parquet",
    "+ load": RESULTS / "experiments/load_90d/predictions_torch_lstm.parquet",
    "+ load & temp": RESULTS
    / "experiments/load_temp_90d/predictions_torch_lstm.parquet",
}
# Slots 1-3 of the validated categorical palette. The legend is not optional: the
# aqua sits at 2.74:1 against the page surface, and a contrast that low obligates
# visible labels rather than relying on colour alone.
EXOG_COLOURS = {"price only": SERIES_1, "+ load": SERIES_2, "+ load & temp": SERIES_3}
ACTUAL_COLOUR = TEXT


def load_exog_variants() -> dict[str, pd.DataFrame]:
    """Load each exog variant once, at app build time.

    Three 15,360-row frames is about a megabyte, so holding them in memory costs
    nothing and spares every date change three parquet reads.
    """
    return {label: pd.read_parquet(path) for label, path in EXOG_VARIANTS.items()}


def default_date(variants: dict[str, pd.DataFrame]):
    """Select default date to be shown in the exog comparison panel as the date
    where including the exog series helps the most."""
    price_only, price_with_exogs = variants["price only"], variants["+ load & temp"]
    # Calculate absolute error for both series
    err_price_only = (price_only["actual"] - price_only["prediction"]).abs()
    err_price_with_exogs = (
        price_with_exogs["actual"] - price_with_exogs["prediction"]
    ).abs()
    # Calculate daily MAE for both series
    daily_price_only = err_price_only.groupby(err_price_only.index.date).mean()
    daily_price_with_exogs = err_price_with_exogs.groupby(
        err_price_with_exogs.index.date
    ).mean()
    # Find date with biggest improvement in MAE
    default_date = (daily_price_with_exogs - daily_price_only).idxmin()

    return default_date


def exog_comparison_figure(variants: dict[str, pd.DataFrame], date) -> go.Figure:
    """One day's 24 hours: what happened, and what each variant predicted."""
    target = pd.Timestamp(date).date()
    fig = go.Figure()

    first = next(iter(variants.values()))
    day = first[first.index.date == target]
    fig.add_scatter(
        x=day.index,
        y=day["actual"],
        name="actual",
        mode="lines",
        line=dict(color=ACTUAL_COLOUR, width=2.5),
        hovertemplate="%{x|%H:%M}<br>actual: $%{y:,.2f}<extra></extra>",
    )
    for label, df in variants.items():
        d = df[df.index.date == target]
        fig.add_scatter(
            x=d.index,
            y=d["prediction"],
            name=label,
            mode="lines",
            line=dict(color=EXOG_COLOURS[label], width=2),
            hovertemplate=f"%{{x|%H:%M}}<br>{label}: $%{{y:,.2f}}<extra></extra>",
        )

    fig.update_layout(
        height=300,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=MUTED, size=11),
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font_size=11
        ),
    )
    fig.update_xaxes(
        title_text="Hour of day (Central)",
        title_font_size=12,
        tickformat="%H:%M",
        showgrid=False,
        linecolor=BORDER,
    )
    fig.update_yaxes(
        title_text="Price ($/MWh)",
        title_font_size=12,
        tickprefix="$",
        gridcolor=GRID,
        zeroline=False,
    )
    return fig


def exog_comparison_card(variants: dict[str, pd.DataFrame]) -> html.Div:
    days = next(iter(variants.values())).index.normalize().unique()
    return html.Div(
        [
            html.Div(
                "Does Feeding It More Inputs Help?",
                style={"fontSize": "16px", "fontWeight": "600", "marginBottom": "2px"},
            ),
            html.Div(
                [
                    "The same model and settings, trained on price alone, on price "
                    "plus system load, and on both plus Houston temperature — "
                    "forecasting one chosen day against what actually happened. ",
                    html.Span(
                        "Opens on the day the extra inputs helped most, out of 640: a "
                        "best case, not a typical one. Over the whole backtest they "
                        "buy about 3.7% on MAE.",
                        style={"color": WARN_TEXT},
                    ),
                ],
                style={"fontSize": "13px", "color": MUTED, "marginBottom": "16px"},
            ),
            html.Div(
                [
                    html.Span(
                        "Day",
                        style={
                            "fontSize": "13px",
                            "color": MUTED,
                            "marginRight": "8px",
                        },
                    ),
                    dcc.DatePickerSingle(
                        id="exog-date",
                        min_date_allowed=days.min().date(),
                        max_date_allowed=days.max().date(),
                        date=default_date(variants),
                        display_format="YYYY-MM-DD",
                    ),
                ],
                style={"marginBottom": "8px"},
            ),
            dcc.Graph(id="exog-chart", config={"displayModeBar": False}),
        ],
        style=CARD,
    )


def backtest_tab(variants: dict[str, pd.DataFrame]) -> html.Div:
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
            "border": f"1px solid {NOTE_BORDER}",
            "borderRadius": "6px",
            "padding": "14px 18px",
            "fontSize": "13px",
            "lineHeight": "1.5",
            "color": NOTE_TEXT,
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
            battery_dispatch_card(),
            exog_comparison_card(variants),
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


def build_app() -> Dash:
    app = Dash(__name__, title="ERCOT price forecast")
    app.index_string = INDEX_TEMPLATE
    # Loaded once here, closed over by the callback below. The alternative -- reading
    # the parquets inside the callback -- would re-read ~1MB three times on every
    # date change, for data that never changes while the process is alive.
    variants = load_exog_variants()

    @app.callback(Output("exog-chart", "figure"), Input("exog-date", "date"))
    def _redraw_exog(date):  # noqa: ANN001  (Dash passes the picker's ISO string)
        return exog_comparison_figure(variants, date)

    live = load_live()
    register_live_callbacks(app, live)

    app.layout = html.Div(
        [
            html.Link(
                rel="stylesheet",
                href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap",
            ),
            html.Div(
                html.Div(
                    "ERCOT price forecast",
                    style={"fontWeight": "600", "fontSize": "15px"},
                ),
                style={
                    "height": "64px",
                    "background": CARD_BG,
                    "borderBottom": f"1px solid {HAIRLINE}",
                    "display": "flex",
                    "alignItems": "center",
                    "padding": "0 32px",
                },
            ),
            dcc.Tabs(
                value="backtest",
                # Without this the unselected tab keeps Dash's own tint, which reads
                # as the active one on a dark page.
                colors={"border": HAIRLINE, "primary": ACCENT, "background": BG},
                children=[
                    dcc.Tab(
                        label="Live Forecast", value="live", children=live_tab(live)
                    ),
                    dcc.Tab(
                        label="Backtest & Diagnosis",
                        value="backtest",
                        children=backtest_tab(variants),
                    ),
                ],
            ),
            html.Div(
                [
                    "Price and load data: ERCOT. ",
                    html.A("Weather data by Open-Meteo.com", href="https://open-meteo.com/",
                           target="_blank", style={"color": MUTED}),
                    " (CC BY 4.0). Independent project. Not affiliated with or "
                    "endorsed by ERCOT.",
                ],
                style={"padding": "0 32px 32px", "fontSize": "12px", "color": MUTED},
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
