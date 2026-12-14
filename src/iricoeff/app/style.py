"""Colours, units, labels and coastlines shared by every view.

Colours follow ``iricoeff.plots`` so the app matches the report figures.
Figures use Streamlit's theme for backgrounds and fonts; nothing here sets
a background colour, so light and dark mode both work.
"""
from __future__ import annotations

import functools
import json
import os

import numpy as np
import pandas as pd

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
          "difference": "Difference (corrected − PyIRI)"}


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
    """'40.0°N', '35.3°S', '0.0°'."""
    if lat == 0:
        return "0.0°"
    return f"{abs(lat):.1f}°{'N' if lat > 0 else 'S'}"


def fmt_lon(lon: float) -> str:
    """'105.3°W', '14.6°E', '0.0°', '180.0°'."""
    if lon == 0 or abs(lon) == 180:
        return f"{abs(lon):.1f}°"
    return f"{abs(lon):.1f}°{'E' if lon > 0 else 'W'}"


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
