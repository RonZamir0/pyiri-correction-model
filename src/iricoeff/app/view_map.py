"""Global map tab (docs/app-spec.md, "View 1: Global map").

Everything that builds a figure or a sentence is a pure function of a
``core.Grid`` and plain values, so it can be tested without Streamlit;
``render`` only reads the widgets and calls them.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from iricoeff.app import core, style

MINUS = "−"          # real minus sign, used in every signed number below


def _signed(v: float, param: str) -> str:
    """'−1.21 MHz' with a real minus sign; positive numbers carry no plus."""
    s = style.fmt_value(abs(v), param)
    return f"{MINUS}{s}" if v < 0 and s != style.fmt_value(0.0, param) else s


def layer_at(grid: core.Grid, param: str, kind: str, hour) -> np.ndarray:
    """The (nlat, nlon) slice of one layer at one hour."""
    return grid.values[param][kind][grid.hours.get_loc(hour)]


def has_values(grid: core.Grid, param: str, kind: str, hour) -> bool:
    return bool(np.isfinite(layer_at(grid, param, kind, hour)).any())


def hover_text(grid: core.Grid, param: str, z: np.ndarray) -> np.ndarray:
    """One string per cell, e.g. '40.0°N 105.0°W: 8.31 MHz'; '—' for NaN."""
    out = np.empty(z.shape, dtype=object)
    for i, la in enumerate(grid.lat):
        for j, lo in enumerate(grid.lon):
            v = z[i, j]
            if np.isfinite(v):
                val = style.fmt_value(float(v), param)
                if v < 0:
                    val = f"{MINUS}{val.lstrip('-')}"
                out[i, j] = f"{style.fmt_place(la, lo)}: {val}"
            else:
                out[i, j] = f"{style.fmt_place(la, lo)}: —"
    return out


def colorbar_title(param: str, kind: str) -> str:
    if kind == "difference":
        return f"Δ {style.axis_title(param)}"
    return style.axis_title(param)


def map_figure(grid: core.Grid, param: str, kind: str, hour,
               show_stations: bool = True) -> go.Figure:
    """Heatmap of one layer at one hour with coastlines and optional stations.

    The colour range is ``core.color_range`` (fixed over the period). Values
    are never clipped; NaN cells are blank.
    """
    z = layer_at(grid, param, kind, hour)
    zmin, zmax = core.color_range(grid, param, kind)
    diverging = kind == "difference"
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        x=grid.lon, y=grid.lat, z=z, text=hover_text(grid, param, z),
        hovertemplate="%{text}<extra></extra>", hoverongaps=False,
        zmin=zmin, zmax=zmax, zmid=0 if diverging else None,
        colorscale=style.DIVERGING if diverging else style.SEQUENTIAL,
        colorbar=dict(title=dict(text=colorbar_title(param, kind), side="right"),
                      len=0.85, lenmode="fraction", y=0.5, yanchor="middle"),
        name=style.LAYERS[kind]))
    cx, cy = style.coastlines()
    for name, width, color in (("Coastlines halo", 2.2, "rgba(255,255,255,0.55)"),
                               ("Coastlines", 0.8, "rgba(40,40,40,0.9)")):
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", hoverinfo="skip",
                                 line=dict(width=width, color=color),
                                 showlegend=False, name=name))
    if show_stations:
        sts = core.stations()
        fig.add_trace(go.Scatter(
            x=[s.lon for s in sts], y=[s.lat for s in sts], mode="markers",
            text=[s.code for s in sts], hovertemplate="%{text}<extra>ionosonde</extra>",
            marker=dict(size=5, color="white", line=dict(width=1, color="black")),
            showlegend=False, name="Stations"))
    fig.update_layout(**style.base_layout(margin=dict(l=10, r=10, t=10, b=10), height=450))
    fig.update_xaxes(range=[-180, 180], dtick=60, title="Longitude (°E)", constrain="domain")
    fig.update_yaxes(range=[-90, 90], dtick=30, title="Latitude (°N)",
                     scaleanchor="x", scaleratio=1, constrain="domain")
    return fig


def hour_line(ctx_hour, summary: dict) -> str:
    """'2024-05-11 06:00 UT · Kp 9.0 · Dst −412 nT'."""
    dst = summary["dst"]
    dst_s = "—" if not np.isfinite(dst) else f"{MINUS if dst < 0 else ''}{abs(dst):.0f} nT"
    kp = summary["kp"]
    kp_s = "—" if not np.isfinite(kp) else f"{kp:.1f}"
    return f"**{style.fmt_hour(ctx_hour)}** · Kp {kp_s} · Dst {dst_s}"


def hmf2_note(grid: core.Grid, param: str, hour, summary: dict) -> str | None:
    """The fallback sentence when hmF2 is shown for an uncorrected hour."""
    if param != "hmF2":
        return None
    i = grid.hours.get_loc(hour)
    if grid.hmf2_corrected[i] or not np.isfinite(grid.values["hmF2"]["pyiri"][i]).any():
        return None
    if not summary["f107_81"] > core.HMF2_LIMIT:
        return "hmF2 not corrected this hour: an input is missing."
    return (f"hmF2 not corrected this hour: 81-day F10.7 is {summary['f107_81']:.1f} sfu, "
            f"above the model's limit of {core.HMF2_LIMIT:.0f} sfu")


def summary_sentence(grid: core.Grid, param: str, hour) -> str | None:
    """'Area-weighted mean change −1.21 MHz; largest −4.80 MHz at 52.5°N 2.5°E.'

    From the difference layer (corrected − PyIRI). The mean is the nanmean
    weighted by cos(latitude), so polar cells do not count as much as
    equatorial ones; "largest" is the largest absolute change with its sign.
    None when the layer has no finite cell.
    """
    d = layer_at(grid, param, "difference", hour)
    ok = np.isfinite(d)
    if not ok.any():
        return None
    if not (d[ok] != 0).any():
        return f"No change this hour: the corrected {param} equals PyIRI's."
    w = np.broadcast_to(np.cos(np.deg2rad(grid.lat))[:, None], d.shape)
    mean = float((d[ok] * w[ok]).sum() / w[ok].sum())
    i, j = np.unravel_index(np.nanargmax(np.abs(d)), d.shape)
    return (f"Area-weighted mean change {_signed(mean, param)}; largest "
            f"{_signed(float(d[i, j]), param)} at {style.fmt_place(grid.lat[i], grid.lon[j])}.")


def negative_note(grid: core.Grid, param: str, kind: str, hour) -> str | None:
    """Caption when the shown foF2 layer has cells below 0 MHz at this hour."""
    if param != "foF2" or kind == "difference":
        return None
    z = layer_at(grid, param, kind, hour)
    neg = np.isfinite(z) & (z < 0)
    n = int(neg.sum())
    if n == 0:
        return None
    zz = np.where(np.isfinite(z), z, np.inf)
    i, j = np.unravel_index(np.argmin(zz), z.shape)
    word = "cell shows" if n == 1 else "cells show"
    return (f"{n} {word} foF2 below 0 MHz, which is not physical: the correction "
            f"extrapolates where there are no ionosondes (lowest {_signed(float(z[i, j]), param)} "
            f"at {style.fmt_place(grid.lat[i], grid.lon[j])}).")


def missing_note(grid: core.Grid, param: str, kind: str, hour) -> str | None:
    """'No values for this hour: ...' when the layer is entirely NaN."""
    if has_values(grid, param, kind, hour):
        return None
    if not has_values(grid, param, "pyiri", hour):
        why = ("PyIRI cannot run on a day without F10.7, and the correction needs "
               "every input.")
    else:
        why = "the correction needs every input and one is missing at this hour."
    return f"No values for this hour: {why} Pick another hour or period."


def render(ctx: core.Context) -> None:
    left, right = st.columns([3, 1])
    kind = left.radio("Layer", list(style.LAYERS), format_func=style.LAYERS.get,
                      key="map_layer", index=2, horizontal=True)
    show = right.checkbox("Stations", value=True, key="map_stations")

    with st.spinner("Computing the global grid for this period: it can take about 10 s, "
                    "once per period."):
        grid = core.global_grid(ctx.period)
    summary = core.hour_summary(ctx.hour)
    st.markdown(hour_line(ctx.hour, summary))
    note = hmf2_note(grid, ctx.param, ctx.hour, summary)
    if note:
        st.warning(note)

    missing = missing_note(grid, ctx.param, kind, ctx.hour)
    if missing:
        st.info(missing)
        return
    fig = map_figure(grid, ctx.param, kind, ctx.hour, show)
    st.plotly_chart(fig, width="stretch", key="map_chart")
    sentence = summary_sentence(grid, ctx.param, ctx.hour)
    if sentence:
        st.markdown(sentence)
    neg = negative_note(grid, ctx.param, kind, ctx.hour)
    if neg:
        st.caption(neg)
