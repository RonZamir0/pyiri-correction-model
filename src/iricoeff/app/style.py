"""Colours, units, labels and coastlines shared by every view.

Colours follow ``iricoeff.plots`` so the app matches the report figures.
Figures use Streamlit's theme for backgrounds and fonts; nothing here sets
a background colour, so light and dark mode both work.
"""
from __future__ import annotations

import functools
import json
import os
import re

import numpy as np
import pandas as pd
from plotly import colors as _plotly_colors

HERE = os.path.dirname(os.path.abspath(__file__))
COASTLINE_FILE = os.path.join(HERE, "ne_110m_coastline.geojson")   # Natural Earth, public domain

UNITS = {"foF2": "MHz", "hmF2": "km", "f107": "sfu", "f107_81": "sfu",
         "kp": "", "dst": "nT", "ae": "nT"}
NAMES = {"foF2": "foF2 (peak plasma frequency)", "hmF2": "hmF2 (peak height)",
         "f107": "F10.7", "f107_81": "F10.7, 81-day mean", "kp": "Kp",
         "dst": "Dst", "ae": "AE"}
DECIMALS = {"foF2": 2, "hmF2": 1}

# series colours (iricoeff.plots palette)
OBSERVED = "#9a9893"          # mid grey: measurements; reads on light and dark themes
PYIRI = "#eb6834"             # orange: PyIRI as shipped
CORRECTED = "#2a78d6"         # blue: the model
ACCENT = "#1baf7a"            # green: thresholds and markers
MUTED = "#8a8984"
FALLBACK_FILL = "rgba(138, 137, 132, 0.18)"   # shading for hours without an hmF2 correction
KP_LEVELS = ((5.0, "#8a8984"), (7.0, "#eb6834"), (np.inf, "#c2362b"))  # (upper bound, colour)

SEQUENTIAL = "Viridis"
DIVERGING = "RdBu_r"          # blue = model lowers the value, red = raises it

LAYERS = {"pyiri": "PyIRI", "corrected": "Corrected",
          "difference": "Difference (corrected − PyIRI)", "spread": "Network spread"}


def theme_safe_scale(name) -> list:
    """A Plotly colour scale as a list, with any colour that Streamlit's chart
    theme uses as a placeholder (#000001 to #000040, swapped for theme
    colours in the browser) nudged off it: Magma starts at #000004, which
    Streamlit draws as pink."""
    out = []
    for pos, c in _plotly_colors.get_colorscale(name):
        if re.fullmatch(r"#0000[0-9a-f]{2}", c.lower()):
            c = "#01" + c[3:]
        out.append([pos, c])
    return out


SPREAD_SCALE = theme_safe_scale("Magma")   # sequential, distinct from the value layers' Viridis
SKILL_SCALE = "RdBu"          # skill map: blue = the model removes error, red = adds it
UNSCORED = "#8a8984"          # hollow markers for stations with too few hours

# Map overlays: each drawn over a dark halo so it reads on any colour scale.
HALO = "rgba(20, 20, 20, 0.75)"
TERMINATOR = "#f4f1e8"        # day/night line, dashed
DIP_EQUATOR = "#ff5ad1"       # magnetic equator, dotted
DIP_EQUATOR_ON_SPREAD = "#3fe0ff"   # on the Magma spread layer, where pink hides
SUN = "#ffc21a"               # subsolar point marker
SELECTED = "#ffffff"          # outline of the selected cell (over a dark halo)


def unit(param: str) -> str:
    return UNITS[param]


def axis_title(param: str) -> str:
    """'foF2 (MHz)', 'Kp'."""
    u = UNITS[param]
    short = {"f107": "F10.7", "f107_81": "F10.7 81-day", "kp": "Kp", "dst": "Dst",
             "ae": "AE"}.get(param, param)
    return f"{short} ({u})" if u else short


def fmt_value(v: float, param: str) -> str:
    """'8.31 MHz', '312.4 km', '—' for NaN."""
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{DECIMALS.get(param, 1)}f} {UNITS[param]}".strip()


def fmt_lat(lat: float) -> str:
    """'40.0°N', '35.3°S', '0.0°' (also for values that round to it)."""
    text = f"{abs(lat):.1f}°"
    if text == "0.0°":
        return text
    return f"{text}{'N' if lat > 0 else 'S'}"


def fmt_lon(lon: float) -> str:
    """'105.3°W', '14.6°E', '0.0°', '180.0°' (also for values that round to them)."""
    text = f"{abs(lon):.1f}°"
    if text in ("0.0°", "180.0°"):
        return text
    return f"{text}{'E' if lon > 0 else 'W'}"


def fmt_place(lat: float, lon: float) -> str:
    return f"{fmt_lat(lat)} {fmt_lon(lon)}"


def fmt_hour(t) -> str:
    """'2024-05-11 06:00 UT'."""
    return pd.Timestamp(t).strftime("%Y-%m-%d %H:%M UT")


@functools.lru_cache(maxsize=1)
def coastlines() -> tuple[np.ndarray, np.ndarray]:
    """Coastline longitudes and latitudes, one array each, with NaN between
    separate lines: ready for a single Plotly scatter trace."""
    with open(COASTLINE_FILE, encoding="utf-8") as fh:
        gj = json.load(fh)
    xs, ys = [], []
    for f in gj["features"]:
        g = f["geometry"]
        parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for line in parts:
            a = np.asarray(line, dtype=float)
            xs += [a[:, 0], [np.nan]]
            ys += [a[:, 1], [np.nan]]
    return np.concatenate(xs), np.concatenate(ys)


def base_layout(**kw) -> dict:
    """Layout defaults shared by every figure; merge with fig.update_layout."""
    out = dict(margin=dict(l=10, r=10, t=30, b=10), hovermode="closest",
               legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    out.update(kw)
    return out
