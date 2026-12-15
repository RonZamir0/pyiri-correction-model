"""Global map tab (docs/app-spec.md, "View 1: Global map").

Everything that builds a figure or a sentence is a pure function of a
``core.Grid`` and plain values, so it can be tested without Streamlit;
``render`` only reads the widgets and calls them.

Map trace order (bottom to top): heatmap, coastlines, overlays (magnetic
equator, day/night line, subsolar point), the invisible cell-centre points
that carry hover and selection, the selected-cell outline, stations.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from iricoeff.app import core, geo, style

MINUS = "−"          # real minus sign, used in every signed number below

TERMINATOR_NAME = "Day/night line"
DIP_EQUATOR_NAME = "Magnetic equator (IGRF, 300 km)"
SUN_NAME = "Subsolar point"
CELLS_NAME = "Cells"
SELECTED_NAME = "Selected cell"
BAND_NAME = "±1 network spread"
NOT_CORRECTED_NAME = f"hmF2 not corrected (81-day F10.7 above {core.HMF2_LIMIT:.0f} sfu)"
ANIMATION_CAPTION = ("The animation plays in your browser; the hour line, notes and summary "
                     "on this page follow the sidebar's hour.")
CELL_CAPTION = ("Click a cell on the map, or pick one here. The band is ±1 standard "
                "deviation across the model's five networks.")
DEFAULT_CELL = (2.5, 2.5)            # (lat, lon) when the hour has no non-zero difference
PLAY_LABEL, PAUSE_LABEL, FROM_START_LABEL = "▶ Play", "❚❚ Pause", "⏮ From start"
FRAME_MS = 300                       # animation speed, per hour
BAR_OVERLAP = 0.03                   # degrees each animated cell bar spills over its edges
TERMINATOR_POINTS = 181              # 2° steps: smooth, and light in every frame
MAP_HEIGHT = 450


def _num(v: float, decimals: int) -> str:
    """'−1.21' with a real minus sign; a value that rounds to 0 has no sign."""
    s = f"{abs(v):.{decimals}f}"
    return f"{MINUS}{s}" if v < 0 and float(s) != 0 else s


def _signed(v: float, param: str) -> str:
    """'−1.21 MHz' with a real minus sign; positive numbers carry no plus."""
    if v is None or not np.isfinite(v):
        return "—"
    return f"{_num(v, style.DECIMALS[param])} {style.unit(param)}"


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
            out[i, j] = f"{style.fmt_place(la, lo)}: {_signed(float(z[i, j]), param)}"
    return out


def place_text(grid: core.Grid) -> np.ndarray:
    """'52.5°N 2.5°E' per cell, (nlat, nlon)."""
    return np.array([[style.fmt_place(la, lo) for lo in grid.lon] for la in grid.lat],
                    dtype=object)


def colorbar_title(param: str, kind: str) -> str:
    if kind == "difference":
        return f"Δ {style.axis_title(param)}"
    if kind == "spread":
        return f"Spread {style.axis_title(param)}"
    return style.axis_title(param)


def colorscale(kind: str) -> str:
    return {"difference": style.DIVERGING, "spread": style.SPREAD_SCALE}.get(kind, style.SEQUENTIAL)


# ---------------------------------------------------------------- map traces

def _heatmap(grid, param, kind, z, **kw) -> go.Heatmap:
    zmin, zmax = core.color_range(grid, param, kind)
    return go.Heatmap(
        x=grid.lon, y=grid.lat, z=z, hoverongaps=False,
        zmin=zmin, zmax=zmax, zmid=0 if kind == "difference" else None,
        colorscale=colorscale(kind),
        colorbar=dict(title=dict(text=colorbar_title(param, kind), side="right"),
                      len=0.85, lenmode="fraction", y=0.5, yanchor="middle"),
        name=style.LAYERS[kind], **kw)


def _coast_traces() -> list:
    cx, cy = (a.astype(np.float32) for a in style.coastlines())    # half the payload
    return [go.Scatter(x=cx, y=cy, mode="lines", hoverinfo="skip",
                       line=dict(width=width, color=color), showlegend=False, name=name)
            for name, width, color in (("Coastlines halo", 2.2, "rgba(255,255,255,0.55)"),
                                       ("Coastlines", 0.8, "rgba(40,40,40,0.9)"))]


def _keep_opacity(opacity: float) -> dict:
    """selected/unselected styles so a selection never dims a trace."""
    return dict(selected=dict(marker=dict(opacity=opacity)),
                unselected=dict(marker=dict(opacity=opacity)))


def terminator_traces(hour) -> list:
    """[halo, line] of the day/night line at ``hour`` (NaN splits at ±180°)."""
    x, y = geo.terminator(hour, n=TERMINATOR_POINTS)
    x, y = x.astype(np.float32), y.astype(np.float32)
    return [go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=False,
                       connectgaps=False, line=dict(width=4, color=style.HALO),
                       name=f"{TERMINATOR_NAME} halo", legendgroup="terminator"),
            go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=True,
                       connectgaps=False, line=dict(width=1.8, color=style.TERMINATOR, dash="dash"),
                       name=TERMINATOR_NAME, legendgroup="terminator")]


def sun_trace(hour) -> go.Scatter:
    """The subsolar point; hover 'Subsolar point 17.8°N 92.4°W'."""
    lat, lon = geo.subsolar_point(hour)
    return go.Scatter(x=[lon], y=[lat], mode="markers", showlegend=False, name=SUN_NAME,
                      text=[f"{SUN_NAME} {style.fmt_place(lat, lon)}"],
                      hovertemplate="%{text}<extra></extra>",
                      marker=dict(symbol="circle", size=14, color=style.SUN,
                                  line=dict(width=2, color=style.HALO)),
                      **_keep_opacity(1.0))


def dip_equator_colour(kind: str) -> str:
    """Pink on the value layers; cyan on the Magma spread layer, where pink hides."""
    return style.DIP_EQUATOR_ON_SPREAD if kind == "spread" else style.DIP_EQUATOR


def dip_equator_traces(when, kind: str = "difference") -> list:
    """[halo, line] of the magnetic equator for ``when`` (the period's start),
    coloured for the layer ``kind``."""
    x, y = geo.dip_equator(when)
    return [go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=False,
                       connectgaps=False, line=dict(width=4, color=style.HALO),
                       name=f"{DIP_EQUATOR_NAME} halo", legendgroup="dip"),
            go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=True,
                       connectgaps=False, line=dict(width=2, color=dip_equator_colour(kind), dash="dot"),
                       name=DIP_EQUATOR_NAME, legendgroup="dip")]


def cells_trace(grid: core.Grid, param: str, z: np.ndarray) -> go.Scatter:
    """An invisible marker at every cell centre: it carries the cell hover
    ('40.0°N 105.0°W: 8.31 MHz') and makes cells clickable and box-selectable
    (Plotly heatmaps emit no point selections). Row-major: point p is cell
    (p // nlon, p % nlon)."""
    LA, LO = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    return go.Scatter(x=LO.ravel(), y=LA.ravel(), mode="markers", name=CELLS_NAME,
                      text=hover_text(grid, param, z).ravel(),
                      hovertemplate="%{text}<extra></extra>", showlegend=False,
                      marker=dict(size=8, opacity=0, color="black"), **_keep_opacity(0.0))


def outline_traces(grid: core.Grid, cell: tuple[float, float]) -> list:
    """[halo, line]: a square around the cell containing ``cell`` (lat, lon)."""
    i, j = core.cell_index(grid, *cell)
    h = float(grid.lat[1] - grid.lat[0]) / 2
    la, lo = float(grid.lat[i]), float(grid.lon[j])
    x = [lo - h, lo + h, lo + h, lo - h, lo - h]
    y = [la - h, la - h, la + h, la + h, la - h]
    return [go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=False,
                       line=dict(width=4.5, color=style.HALO), name=f"{SELECTED_NAME} halo"),
            go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=False,
                       line=dict(width=2, color=style.SELECTED), name=SELECTED_NAME)]


def stations_trace() -> go.Scatter:
    sts = core.stations()
    return go.Scatter(
        x=[s.lon for s in sts], y=[s.lat for s in sts], mode="markers",
        text=[s.code for s in sts], hovertemplate="%{text}<extra>ionosonde</extra>",
        marker=dict(size=5, color="white", line=dict(width=1, color="black")),
        showlegend=False, name="Stations", **_keep_opacity(1.0))


def _layout(fig: go.Figure, overlays: bool, height: int = MAP_HEIGHT, bottom: int = 10) -> None:
    legend = dict(orientation="h", yanchor="top", y=-0.13, x=0, xanchor="left",
                  bgcolor=style.HALO, font=dict(color=style.TERMINATOR))
    fig.update_layout(**style.base_layout(margin=dict(l=10, r=10, t=10, b=bottom),
                                          height=height, showlegend=overlays, legend=legend))
    fig.update_xaxes(range=[-180, 180], dtick=60, title="Longitude (°E)", constrain="domain")
    fig.update_yaxes(range=[-90, 90], dtick=30, title="Latitude (°N)",
                     scaleanchor="x", scaleratio=1, constrain="domain")


def map_figure(grid: core.Grid, param: str, kind: str, hour,
               show_stations: bool = True, overlays: bool = False,
               cell: tuple[float, float] | None = None) -> go.Figure:
    """Heatmap of one layer at one hour with coastlines, optional overlays
    (day/night line and subsolar point at ``hour``, magnetic equator at the
    period's start), the selected-cell outline and stations.

    The colour range is ``core.color_range`` (fixed over the period). Values
    are never clipped; NaN cells are blank. Hover and selection come from
    the invisible cell-centre trace, so the heatmap itself skips hover.
    """
    z = layer_at(grid, param, kind, hour)
    fig = go.Figure()
    fig.add_trace(_heatmap(grid, param, kind, z, hoverinfo="skip"))
    fig.add_traces(_coast_traces())
    if overlays:
        fig.add_traces(dip_equator_traces(grid.hours[0], kind))
        fig.add_traces(terminator_traces(hour))
        fig.add_trace(sun_trace(hour))
    fig.add_trace(cells_trace(grid, param, z))
    if cell is not None:
        fig.add_traces(outline_traces(grid, cell))
    if show_stations:
        fig.add_trace(stations_trace())
    _layout(fig, overlays, bottom=40 if overlays else 10)
    return fig


# ---------------------------------------------------------------- animation

def frame_label(grid: core.Grid, param: str, kind: str, hour) -> str:
    """'05-11 06:00', or '05-11 06:00 (no values)' for an empty hour."""
    s = pd.Timestamp(hour).strftime("%m-%d %H:%M")
    return s if has_values(grid, param, kind, hour) else f"{s} (no values)"


def _value_strings(z: np.ndarray, param: str) -> np.ndarray:
    """Per-cell value text for animated hover, real minus sign; '' for NaN
    (NaN cells have no hover)."""
    d = style.DECIMALS[param]
    return np.array([["" if not np.isfinite(v) else _num(float(v), d) for v in row]
                     for row in z], dtype=object)


def bar_geometry(grid: core.Grid) -> dict:
    """x, base, height and width of one bar per cell (row-major, as the cell
    points), each ``BAR_OVERLAP`` degrees larger than the cell on every side
    so neighbours overlap and no seam shows."""
    LA, LO = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    half = float(grid.lat[1] - grid.lat[0]) / 2 + BAR_OVERLAP
    return dict(x=LO.ravel().astype(np.float32), base=(LA.ravel() - half).astype(np.float32),
                height=2 * half, width=2 * half)


def animation_figure(grid: core.Grid, param: str, kind: str, hour,
                     show_stations: bool = True, overlays: bool = False,
                     cell: tuple[float, float] | None = None) -> go.Figure:
    """The map as a Plotly animation over every hour of the period.

    One frame per hour (named by ``style.fmt_hour``), starting at ``hour``:
    the initial data and ``sliders[0].active`` are that hour; Play runs from
    it to the end, From start runs the whole period, neither wraps.

    The cells are one ``go.Bar`` trace, a bar per cell, not a heatmap: a
    heatmap is redrawn as a new image each frame, blank until it paints, so
    it flashes; the bars are SVG paths that Plotly keeps and recolours.
    Animate calls use ``redraw: true`` because Plotly (3.7, Streamlit's
    bundle) does not restyle bar colours in a ``redraw: false`` transition:
    the data changes but the paths keep the first frame's fill. With a
    redraw the same 2592 paths are reused; only axis ticks, titles and the
    colourbar gradient are rebuilt. A NaN cell has height 0 (blank). Frames carry only the
    bars' colours (and heights, if the NaN cells change within the period)
    and, with overlays, the day/night line and subsolar point
    (``frame.traces`` names their indices); colour range, coastlines,
    magnetic equator, outline and stations stay fixed. The hover is
    '52.5°N 2.5°E: 8.31 MHz': the place is the static ``hovertext``; the
    value is Plotly's ``%{marker.color}``, or, for a layer with negative
    values, a per-frame ``customdata`` string, because Plotly's number
    format writes a hyphen, not the real minus sign. No cell-centre trace:
    no selection here.
    """
    hours = grid.hours
    k = hours.get_loc(hour)
    u = style.unit(param)
    cube = grid.values[param][kind]
    negative = bool((cube[np.isfinite(cube)] < 0).any())
    if negative:
        template = f"%{{hovertext}}: %{{customdata}} {u}<extra></extra>"
    else:
        template = (f"%{{hovertext}}: %{{marker.color:.{style.DECIMALS[param]}f}} {u}"
                    "<extra></extra>")
    geom = bar_geometry(grid)
    masks = np.isfinite(cube).reshape(hours.size, -1)
    heights_move = not (masks == masks[0]).all()      # NaN cells change within the period

    def heights(h):
        ok = np.isfinite(layer_at(grid, param, kind, h)).ravel()
        return np.where(ok, geom["height"], 0.0).astype(np.float32)

    def bar_update(h, first=False):
        z = layer_at(grid, param, kind, h).astype(np.float32)
        upd = dict(type="bar", marker=dict(color=z.ravel()))
        if heights_move or first:
            upd["y"] = heights(h)
        if negative:
            upd["customdata"] = _value_strings(z, param).ravel()
        return upd

    zmin, zmax = core.color_range(grid, param, kind)
    first = bar_update(hours[k], first=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=geom["x"], base=geom["base"], y=first["y"], width=geom["width"],
        customdata=first.get("customdata"), hovertext=place_text(grid).ravel(),
        hovertemplate=template, textposition="none", showlegend=False,
        name=style.LAYERS[kind],
        marker=dict(color=first["marker"]["color"], colorscale=colorscale(kind),
                    cmin=zmin, cmax=zmax, cmid=0 if kind == "difference" else None,
                    line=dict(width=0), showscale=True,
                    colorbar=dict(title=dict(text=colorbar_title(param, kind), side="right"),
                                  len=0.85, lenmode="fraction", y=0.5, yanchor="middle"))))
    fig.add_traces(_coast_traces())
    moving = [0]
    if overlays:
        fig.add_traces(dip_equator_traces(hours[0], kind))
        moving += [len(fig.data), len(fig.data) + 1, len(fig.data) + 2]
        fig.add_traces(terminator_traces(hours[k]))
        fig.add_trace(sun_trace(hours[k]))
    if cell is not None:
        fig.add_traces(outline_traces(grid, cell))
    if show_stations:
        fig.add_trace(stations_trace())

    names = [style.fmt_hour(h) for h in hours]
    frames = []
    for h, name in zip(hours, names):
        data = [bar_update(h)]
        if overlays:
            halo, line = terminator_traces(h)
            sun = sun_trace(h)
            data += [dict(type="scatter", x=halo.x, y=halo.y),
                     dict(type="scatter", x=line.x, y=line.y),
                     dict(type="scatter", x=sun.x, y=sun.y, text=sun.text)]
        frames.append(go.Frame(name=name, data=data, traces=moving))
    fig.frames = frames

    still = dict(mode="immediate", frame=dict(duration=0, redraw=True),
                 transition=dict(duration=0))
    steps = [dict(method="animate", label=frame_label(grid, param, kind, h),
                  args=[[name], still]) for h, name in zip(hours, names)]
    # Play: the sidebar's hour to the end, never wrapping. Plotly's
    # ``fromcurrent`` trims the list to the frames after the shown one only
    # when that frame is strictly inside it; otherwise it plays the whole
    # list. So: fresh -> k..end; shown hour after k -> on to the end; shown
    # hour before k, at k or at the last hour -> k..end again.
    # From start: the whole period from its first hour.
    play = dict(frame=dict(duration=FRAME_MS, redraw=True), fromcurrent=True,
                transition=dict(duration=0), mode="immediate")
    from_start = dict(frame=dict(duration=FRAME_MS, redraw=True), fromcurrent=False,
                      transition=dict(duration=0), mode="immediate")
    pause = dict(mode="immediate", frame=dict(duration=0, redraw=False),
                 transition=dict(duration=0))
    _layout(fig, overlays, height=MAP_HEIGHT + 90, bottom=130 if overlays else 100)
    fig.update_layout(
        barmode="overlay", bargap=0,
        legend=dict(y=-0.33),
        updatemenus=[dict(type="buttons", direction="left", showactive=False,
                          x=0, xanchor="left", y=-0.12, yanchor="top", pad=dict(t=0, r=10),
                          buttons=[dict(label=PLAY_LABEL, method="animate",
                                        args=[names[k:], play]),
                                   dict(label=PAUSE_LABEL, method="animate",
                                        args=[[None], pause]),
                                   dict(label=FROM_START_LABEL, method="animate",
                                        args=[list(names), from_start])])],
        sliders=[dict(active=k, steps=steps, x=0.36, len=0.64, y=-0.08, yanchor="top",
                      pad=dict(t=0, b=0), ticklen=2,
                      # Plotly thins the step labels so they never overlap
                      currentvalue=dict(visible=True, prefix="Hour ", xanchor="right"))])
    return fig


# ---------------------------------------------------------------- text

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


def summary_sentence(grid: core.Grid, param: str, hour, kind: str = "difference") -> str | None:
    """'Area-weighted mean change −1.21 MHz; largest −4.80 MHz at 52.5°N 2.5°E.'

    From the difference layer (corrected − PyIRI), or with ``kind="spread"``
    from the network spread: 'Area-weighted mean spread 0.21 MHz; largest
    0.93 MHz at ...'. The mean is the nanmean weighted by cos(latitude), so
    polar cells do not count as much as equatorial ones; "largest" is the
    largest absolute value with its sign. None when the layer has no finite
    cell.
    """
    spread = kind == "spread"
    d = layer_at(grid, param, "spread" if spread else "difference", hour)
    ok = np.isfinite(d)
    if not ok.any():
        return None
    if not (d[ok] != 0).any():
        if spread:
            return f"No spread this hour: the corrected {param} equals PyIRI's for every network."
        return f"No change this hour: the corrected {param} equals PyIRI's."
    w = np.broadcast_to(np.cos(np.deg2rad(grid.lat))[:, None], d.shape)
    mean = float((d[ok] * w[ok]).sum() / w[ok].sum())
    i, j = np.unravel_index(np.nanargmax(np.abs(d)), d.shape)
    word = "spread" if spread else "change"
    return (f"Area-weighted mean {word} {_signed(mean, param)}; largest "
            f"{_signed(float(d[i, j]), param)} at {style.fmt_place(grid.lat[i], grid.lon[j])}.")


def negative_note(grid: core.Grid, param: str, kind: str, hour) -> str | None:
    """Caption when the shown foF2 layer (PyIRI or corrected) has cells below 0 MHz."""
    if param != "foF2" or kind not in ("pyiri", "corrected"):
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


# ---------------------------------------------------------------- cell selection

def default_cell(grid: core.Grid, param: str, hour) -> tuple[float, float]:
    """(lat, lon) of the cell with the largest absolute difference at ``hour``;
    2.5°N 2.5°E when the hour has no finite non-zero difference."""
    d = layer_at(grid, param, "difference", hour)
    a = np.where(np.isfinite(d), np.abs(d), 0.0)
    if not (a > 0).any():
        i, j = core.cell_index(grid, *DEFAULT_CELL)
    else:
        i, j = np.unravel_index(np.argmax(a), a.shape)
    return float(grid.lat[i]), float(grid.lon[j])


def cell_from_points(grid: core.Grid, points) -> tuple[float, float] | None:
    """The cell picked by a Plotly selection: the cell containing the mean of
    the selected points' (x, y) = (lon, lat), which is the cell whose centre
    is nearest that mean. A clicked cell picks itself; a station picks the
    cell containing it. None for an empty selection (change nothing)."""
    xs, ys = [], []
    for p in points or []:
        try:
            x, y = float(p["x"]), float(p["y"])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            xs.append(x)
            ys.append(y)
    if not xs:
        return None
    i, j = core.cell_index(grid, float(np.mean(ys)), float(np.mean(xs)))
    return float(grid.lat[i]), float(grid.lon[j])


def _on_select(grid: core.Grid) -> None:
    """``on_select`` callback of the static map: set the cell pickers."""
    try:
        points = st.session_state["map_chart"]["selection"]["points"]
    except (KeyError, TypeError, AttributeError):
        return
    cell = cell_from_points(grid, points)
    if cell is not None:
        st.session_state["map_cell_lat"], st.session_state["map_cell_lon"] = cell


# ---------------------------------------------------------------- cell chart

def limit_runs(hours: pd.DatetimeIndex, hmf2_corrected, pyiri, f107_81) -> list:
    """Contiguous runs (first hour, last hour) where hmF2 was left to PyIRI
    because the 81-day F10.7 is above the limit (as the Station view).
    Hours uncorrected for a missing input are not included."""
    flag = (~np.asarray(hmf2_corrected, bool) & np.isfinite(np.asarray(pyiri, float))
            & (np.asarray(f107_81, float) > core.HMF2_LIMIT))
    runs, start = [], None
    for i, on in enumerate(flag):
        if on and start is None:
            start = i
        if start is not None and (not on or i == len(flag) - 1):
            runs.append((hours[start], hours[i if on else i - 1]))
            start = None
    return runs


def _band(t: pd.DatetimeIndex, mid: np.ndarray, sd: np.ndarray):
    """x, y of a filled ±sd polygon per run of finite values, None between."""
    ok = np.isfinite(mid) & np.isfinite(sd)
    xs, ys = [], []
    i = 0
    while i < ok.size:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < ok.size and ok[j + 1]:
            j += 1
        seg = slice(i, j + 1)
        xs += list(t[seg]) + list(t[seg][::-1]) + [None]
        ys += list(mid[seg] + sd[seg]) + list((mid[seg] - sd[seg])[::-1]) + [None]
        i = j + 1
    return xs, ys


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    return f"rgba({int(h[:2], 16)}, {int(h[2:4], 16)}, {int(h[4:], 16)}, {alpha})"


def cell_figure(grid: core.Grid, param: str, cell: tuple[float, float], hour,
                f107_81=None) -> go.Figure:
    """PyIRI and corrected at one cell over the period, the corrected line
    with a ±1 network-spread band, a marker at ``hour``, NaN as gaps and, for
    hmF2, the limit hours shaded. Title: the cell, e.g. '52.5°N 2.5°E'."""
    i, j = core.cell_index(grid, *cell)
    t = grid.hours
    v = grid.values[param]
    py = np.asarray(v["pyiri"][:, i, j], dtype=float)
    co = np.asarray(v["corrected"][:, i, j], dtype=float)
    sd = np.asarray(v["spread"][:, i, j], dtype=float)
    u = style.unit(param)
    x_hover = "%{x|%Y-%m-%d %H:%M} UT"
    fig = go.Figure()
    bx, by = _band(t, co, sd)
    fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", fill="toself", name=BAND_NAME,
                             fillcolor=_rgba(style.CORRECTED, 0.22), line=dict(width=0),
                             hoverinfo="skip", connectgaps=False))
    fig.add_trace(go.Scatter(
        x=t, y=py, mode="lines", name="PyIRI", line=dict(color=style.PYIRI, width=4),
        connectgaps=False, text=[_signed(a, param) for a in py],
        hovertemplate=f"{x_hover}<br>PyIRI %{{text}}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=t, y=co, mode="lines", name="Corrected", line=dict(color=style.CORRECTED, width=2),
        connectgaps=False,
        text=[f"{_signed(a, param)} ± {_signed(b, param)}" for a, b in zip(co, sd)],
        hovertemplate=f"{x_hover}<br>corrected %{{text}}<extra></extra>"))
    if param == "hmF2" and f107_81 is not None:
        runs = limit_runs(t, grid.hmf2_corrected, py, f107_81)
        for a, b in runs:            # each hour is centred on its time
            fig.add_vrect(x0=a - pd.Timedelta(minutes=30), x1=b + pd.Timedelta(minutes=30),
                          fillcolor=style.FALLBACK_FILL, line_width=0, layer="below")
        if runs:
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers", name=NOT_CORRECTED_NAME,
                marker=dict(symbol="square", size=12, color=style.FALLBACK_FILL),
                hoverinfo="skip"))
    fig.add_vline(x=pd.Timestamp(hour), line=dict(color=style.ACCENT, width=1.5, dash="dash"))
    fig.update_layout(**style.base_layout(
        title=dict(text=style.fmt_place(grid.lat[i], grid.lon[j]), x=0, xanchor="left",
                   y=0.97, yanchor="top"),
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1, xanchor="right"),
        xaxis_title="Time (UT)", yaxis_title=style.axis_title(param), height=380))
    return fig


# ---------------------------------------------------------------- page

def _ensure_cell(grid: core.Grid, param: str, hour) -> None:
    """Set the cell pickers' default once per session (or when a stored
    value is not a cell centre)."""
    lat, lon = st.session_state.get("map_cell_lat"), st.session_state.get("map_cell_lon")
    if lat in list(grid.lat) and lon in list(grid.lon):
        return
    st.session_state["map_cell_lat"], st.session_state["map_cell_lon"] = \
        default_cell(grid, param, hour)


def cell_section(grid: core.Grid, ctx: core.Context) -> None:
    st.subheader("One cell through the period")
    left, right, _ = st.columns([1, 1, 2])
    left.selectbox("Cell latitude", [float(a) for a in grid.lat], key="map_cell_lat",
                   format_func=style.fmt_lat)
    right.selectbox("Cell longitude", [float(a) for a in grid.lon], key="map_cell_lon",
                    format_func=style.fmt_lon)
    cell = (st.session_state["map_cell_lat"], st.session_state["map_cell_lon"])
    f107_81 = (core.driver_series(ctx.period)["f107_81"].to_numpy()
               if ctx.param == "hmF2" else None)
    st.plotly_chart(cell_figure(grid, ctx.param, cell, ctx.hour, f107_81), width="stretch",
                    key="map_cell_chart")
    st.caption(CELL_CAPTION)


def render(ctx: core.Context) -> None:
    # defaults through session state, not the widgets' value/index: main.py
    # re-assigns these keys every run, and a widget default on top of that
    # makes Streamlit log a warning
    for key, default in (("map_layer", "difference"), ("map_stations", True),
                         ("map_overlays", True), ("map_animate", False)):
        st.session_state.setdefault(key, default)
    kind = st.radio("Layer", list(style.LAYERS), format_func=style.LAYERS.get,
                    key="map_layer", horizontal=True)
    c_st, c_ov, c_an, _ = st.columns([1, 2, 1, 2], vertical_alignment="center")
    show = c_st.checkbox("Stations", key="map_stations")
    overlays = c_ov.checkbox("Day/night line and magnetic equator", key="map_overlays")
    animate = c_an.toggle("Animate", key="map_animate")

    with st.spinner("Computing the global grid for this period: it can take about 10 s, "
                    "once per period."):
        grid = core.global_grid(ctx.period)
    _ensure_cell(grid, ctx.param, ctx.hour)
    cell = (st.session_state["map_cell_lat"], st.session_state["map_cell_lon"])
    summary = core.hour_summary(ctx.hour)
    st.markdown(hour_line(ctx.hour, summary))
    note = hmf2_note(grid, ctx.param, ctx.hour, summary)
    if note:
        st.warning(note)

    missing = missing_note(grid, ctx.param, kind, ctx.hour)
    if missing:
        st.info(missing)
    if animate:
        if np.isfinite(grid.values[ctx.param][kind]).any():
            fig = animation_figure(grid, ctx.param, kind, ctx.hour, show, overlays, cell)
            st.plotly_chart(fig, width="stretch", key="map_animation")
            st.caption(ANIMATION_CAPTION)
    elif not missing:
        fig = map_figure(grid, ctx.param, kind, ctx.hour, show, overlays, cell)
        st.plotly_chart(fig, width="stretch", key="map_chart",
                        on_select=functools.partial(_on_select, grid),
                        selection_mode=("points", "box"))
    if not missing:
        sentence = summary_sentence(grid, ctx.param, ctx.hour, kind)
        if sentence:
            st.markdown(sentence)
        neg = negative_note(grid, ctx.param, kind, ctx.hour)
        if neg:
            st.caption(neg)
    cell_section(grid, ctx)
