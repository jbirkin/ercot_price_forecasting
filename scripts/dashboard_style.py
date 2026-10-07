"""Colours, fonts and the card style shared by every dashboard tab.

One switch picks the theme for the whole app: DASHBOARD_THEME=dark (the default) or
light. Every colour used anywhere in the dashboard is named here, so a tab never
carries a literal that only reads on one background.

Chart series colours come from a validated categorical palette (checked with the
dataviz validator in both modes: adjacent-pair CVD delta-E >= 9, all four >= 3:1
against the dark card). The dark values are the same four hues stepped for a dark
surface, not a separate palette. The UI accent is series 1, so chrome and marks agree.
"""
import os

import plotly.graph_objects as go
import plotly.io as pio

THEME = os.environ.get("DASHBOARD_THEME", "dark")

_PALETTES = {
    "light": dict(
        bg="#f5f6f8", card="#ffffff", border="#dfe1e6", hairline="#e5e7eb", grid="#eceef1",
        text="#16181d", muted="#6b7280", de_emphasis="#b5b4ab",
        series=("#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6"),
        tint="#e8f0fb", note_border="#dbe3f7", note_text="#3c4453",
        winner_row="#fbfcfe", warn_text="#8a6d3b",
        charge="#dcebfb", discharge="#fde3d6",
    ),
    "dark": dict(
        bg="#121317", card="#1b1d22", border="#30333b", hairline="#2a2d34", grid="#282b32",
        text="#eceef2", muted="#9aa1ad", de_emphasis="#7c8089",
        series=("#3987e5", "#d95926", "#199e6e", "#9085e9"),
        tint="#1f2a3b", note_border="#2c3a52", note_text="#c3cad6",
        winner_row="#20232a", warn_text="#d9b36a",
        charge="#1f3a5f", discharge="#5a2f1c",
    ),
}
if THEME not in _PALETTES:
    raise ValueError(f"DASHBOARD_THEME must be one of {sorted(_PALETTES)}, got {THEME!r}")
_P = _PALETTES[THEME]

BG = _P["bg"]
CARD_BG = _P["card"]
BORDER = _P["border"]
HAIRLINE = _P["hairline"]
GRID = _P["grid"]
TEXT = _P["text"]
MUTED = _P["muted"]
SERIES_1, SERIES_2, SERIES_3, SERIES_4 = _P["series"]
DE_EMPHASIS = _P["de_emphasis"]
ACCENT = SERIES_1
ACCENT_TINT = _P["tint"]
NOTE_BORDER = _P["note_border"]
NOTE_TEXT = _P["note_text"]
WINNER_ROW = _P["winner_row"]
WARN_TEXT = _P["warn_text"]
CHARGE_FILL = _P["charge"]
DISCHARGE_FILL = _P["discharge"]
FONT = "'IBM Plex Sans', system-ui, -apple-system, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, Menlo, monospace"

CARD = {
    "background": CARD_BG,
    "border": f"1px solid {BORDER}",
    "borderRadius": "6px",
    "padding": "24px",
}

# Hover boxes are drawn by Plotly, not by the page, so they need the palette too.
pio.templates["ercot"] = go.layout.Template(
    layout=dict(
        hoverlabel=dict(bgcolor=CARD_BG, bordercolor=BORDER, font=dict(color=TEXT, family=FONT)),
    )
)
pio.templates.default = "plotly+ercot"

# Dash's own components (tabs, dropdown, date picker) are styled through these CSS
# variables. They are set on :root because dropdown menus are drawn outside the app's
# own container.
INDEX_TEMPLATE = f"""<!DOCTYPE html>
<html>
  <head>
    {{%metas%}}
    <title>{{%title%}}</title>
    {{%favicon%}}
    {{%css%}}
    <style>
      :root {{
        color-scheme: {THEME};
        --Dash-Fill-Inverse-Strong: {CARD_BG};
        --Dash-Text-Primary: {TEXT};
        --Dash-Text-Strong: {TEXT};
        --Dash-Text-Weak: {MUTED};
        --Dash-Text-Disabled: {MUTED};
        --Dash-Stroke-Strong: {BORDER};
        --Dash-Stroke-Weak: {HAIRLINE};
        --Dash-Fill-Interactive-Strong: {ACCENT};
        --Dash-Fill-Interactive-Weak: {GRID};
        --Dash-Fill-Primary-Hover: {GRID};
        --Dash-Fill-Primary-Active: {ACCENT_TINT};
        --Dash-Fill-Disabled: {GRID};
      }}
      body {{ margin: 0; background: {BG}; color: {TEXT}; }}
    </style>
  </head>
  <body>
    {{%app_entry%}}
    <footer>
      {{%config%}}
      {{%scripts%}}
      {{%renderer%}}
    </footer>
  </body>
</html>"""
