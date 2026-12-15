"""Global map view: figure and text builders (matrix rows M1 to M9, M12 to M20).

M10 (dateline and poles) and M11 (themes) are manual checks.
"""
import dataclasses
import os

import numpy as np
import pandas as pd
import pytest

from iricoeff.app import core, style, view_map

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(ROOT, "data", "drivers.parquet")),
    reason="data/drivers.parquet not present")

MINUS = "−"


@pytest.fixture(scope="module")
def grid():
    return core.global_grid(core.FEATURED[0])          # May 2024 storm


@pytest.fixture(scope="module")
def neg_hour(grid):
    z = grid.values["foF2"]["corrected"]
    i = int(np.argmax([(z[k] < 0).sum() for k in range(len(grid.hours))]))
    assert (z[i] < 0).any()
    return grid.hours[i]


def kinds():
    return [(p, k) for p in ("foF2", "hmF2") for k in core.KINDS]


def heat(fig):
    return fig.data[0]


def ref_scale(scale):
    """[(position, colour), ...] of a scale given by name or as a list of stops."""
    from plotly import colors
    if isinstance(scale, str):
        return [(float(a), b) for a, b in colors.get_colorscale(scale)]
    return [(float(a), b) for a, b in scale]


def stops(trace_):
    return [(float(a), b) for a, b in trace_.colorscale]


def trace(fig, name):
    found = [t for t in fig.data if t.name == name]
    assert len(found) == 1, (name, [t.name for t in fig.data])
    return found[0]


def names(fig):
    return [t.name for t in fig.data]


@pytest.mark.parametrize("param,kind", kinds())
def test_m1_one_heatmap_with_unit_title(grid, param, kind):  # M1
    fig = view_map.map_figure(grid, param, kind, grid.hours[10])
    assert [t.type for t in fig.data].count("heatmap") == 1
    title = heat(fig).colorbar.title.text
    assert style.unit(param) in title
    assert title.startswith("Δ") == (kind == "difference")
    assert title.startswith("Spread") == (kind == "spread")
    assert np.array_equal(heat(fig).x, grid.lon) and np.array_equal(heat(fig).y, grid.lat)
    assert fig.layout.xaxis.range == (-180, 180) and fig.layout.yaxis.range == (-90, 90)
    assert fig.layout.yaxis.scaleanchor == "x"


@pytest.mark.parametrize("kind,scale,mid", [("pyiri", style.SEQUENTIAL, None),
                                            ("corrected", style.SEQUENTIAL, None),
                                            ("difference", style.DIVERGING, 0),
                                            ("spread", style.SPREAD_SCALE, None)])
def test_m2_colour_scale(grid, kind, scale, mid):  # M2
    h = heat(view_map.map_figure(grid, "foF2", kind, grid.hours[3]))
    assert h.colorscale is not None
    assert h.zmid == mid
    ref = ref_scale(scale)
    got = stops(h)
    assert got[0][1] == ref[0][1] and got[-1][1] == ref[-1][1]
    if not isinstance(scale, str):            # a list scale is passed through stop for stop
        assert got == ref


@pytest.mark.parametrize("param,kind", kinds())
def test_m3_fixed_range(grid, param, kind):  # M3
    want = core.color_range(grid, param, kind)
    for i in (0, 40, len(grid.hours) - 1):
        h = heat(view_map.map_figure(grid, param, kind, grid.hours[i]))
        assert (h.zmin, h.zmax) == want
    if kind == "difference":
        assert want[0] == -want[1]


def test_m4_coastlines(grid):  # M4
    fig = view_map.map_figure(grid, "foF2", "difference", grid.hours[0])
    coast = [t for t in fig.data if t.name in ("Coastlines", "Coastlines halo")]
    assert [t.name for t in coast] == ["Coastlines halo", "Coastlines"]
    assert coast[0].line.width > coast[1].line.width
    assert fig.data.index(coast[0]) > 0          # drawn over the heatmap
    for c in coast:
        assert c.type == "scatter" and c.mode == "lines" and c.hoverinfo == "skip"
        assert c.showlegend is False
        x, y = np.asarray(c.x, float), np.asarray(c.y, float)
        assert np.nanmin(x) >= -180 and np.nanmax(x) <= 180
        assert np.nanmin(y) >= -90 and np.nanmax(y) <= 90
        assert np.isfinite(x).sum() > 100
    assert fig.layout.height == 450
    cb = fig.data[0].colorbar
    assert cb.len == 0.85 and cb.lenmode == "fraction" and cb.y == 0.5


def test_m5_stations_toggle(grid):  # M5
    on = view_map.map_figure(grid, "foF2", "difference", grid.hours[0], True)
    off = view_map.map_figure(grid, "foF2", "difference", grid.hours[0], False)
    st = [t for t in on.data if t.name == "Stations"]
    assert len(st) == 1 and len(st[0].x) == len(core.stations()) == 103
    assert list(st[0].text) == [s.code for s in core.stations()]
    assert not [t for t in off.data if t.name == "Stations"]


def cell_text(fig, grid):
    """The cell hover texts as (nlat, nlon), from the cell-centre trace."""
    return np.asarray(trace(fig, view_map.CELLS_NAME).text, dtype=object).reshape(
        grid.lat.size, grid.lon.size)


def test_m6_hover_format(grid):  # M6
    z = view_map.layer_at(grid, "foF2", "corrected", grid.hours[5])
    fig = view_map.map_figure(grid, "foF2", "corrected", grid.hours[5])
    text = cell_text(fig, grid)
    cells = trace(fig, view_map.CELLS_NAME)
    assert cells.hovertemplate == "%{text}<extra></extra>"
    assert heat(fig).hoverinfo == "skip"           # the heatmap leaves hover to the cells
    i = int(np.argmin(np.abs(grid.lat - 42.5)))
    j = int(np.argmin(np.abs(grid.lon + 102.5)))
    assert text[i][j] == f"42.5°N 102.5°W: {z[i, j]:.2f} MHz"
    i2 = int(np.argmin(np.abs(grid.lat + 42.5)))
    j2 = int(np.argmin(np.abs(grid.lon - 17.5)))
    assert text[i2][j2].startswith("42.5°S 17.5°E: ")
    flat = [s for row in text for s in row]
    assert not any("nan" in s.lower() for s in flat)
    assert all(s.endswith(" MHz") for s in flat)


def test_m6_hover_nan_is_dash(grid):  # M6
    g = dataclasses.replace(grid, values={p: {k: v.copy() for k, v in d.items()}
                                          for p, d in grid.values.items()})
    g.values["foF2"]["corrected"][0, 2, 3] = np.nan
    text = cell_text(view_map.map_figure(g, "foF2", "corrected", g.hours[0]), g)
    assert text[2][3].endswith(": —") and "nan" not in text[2][3]


def _fallback_index(grid):
    return int(np.argmin(grid.hmf2_corrected))


def test_m7_hmf2_fallback_note(grid):  # M7
    i = _fallback_index(grid)
    assert not grid.hmf2_corrected[i]
    h = grid.hours[i]
    s = core.hour_summary(h)
    note = view_map.hmf2_note(grid, "hmF2", h, s)
    assert note == (f"hmF2 not corrected this hour: 81-day F10.7 is {s['f107_81']:.1f} sfu, "
                    "above the model's limit of 157 sfu")
    assert view_map.hmf2_note(grid, "foF2", h, s) is None


def test_m7_no_note_when_corrected():  # M7
    g = core.global_grid(core.FEATURED[4])
    assert g.hmf2_corrected.all()
    h = g.hours[0]
    assert view_map.hmf2_note(g, "hmF2", h, core.hour_summary(h)) is None


def test_m8_all_nan_hour(grid):  # M8
    vals = {p: {k: v.copy() for k, v in d.items()} for p, d in grid.values.items()}
    for p in vals:
        for k in vals[p]:
            vals[p][k][4] = np.nan
    g = dataclasses.replace(grid, values=vals)
    for kind in ("pyiri", "corrected", "difference"):
        msg = view_map.missing_note(g, "foF2", kind, g.hours[4])
        assert msg.startswith("No values for this hour: PyIRI cannot run") and "F10.7" in msg
        assert view_map.missing_note(g, "foF2", kind, g.hours[5]) is None
    assert view_map.summary_sentence(g, "foF2", g.hours[4]) is None


def test_m8_correction_missing_only(grid):  # M8
    vals = {p: {k: v.copy() for k, v in d.items()} for p, d in grid.values.items()}
    vals["foF2"]["corrected"][4] = np.nan
    g = dataclasses.replace(grid, values=vals)
    msg = view_map.missing_note(g, "foF2", "corrected", g.hours[4])
    assert msg.startswith("No values for this hour: the correction needs every input")
    assert view_map.missing_note(g, "foF2", "pyiri", g.hours[4]) is None


def test_m8_partial_nan_still_draws(grid):  # M8
    vals = {p: {k: v.copy() for k, v in d.items()} for p, d in grid.values.items()}
    vals["foF2"]["corrected"][4][:10] = np.nan
    g = dataclasses.replace(grid, values=vals)
    assert view_map.missing_note(g, "foF2", "corrected", g.hours[4]) is None
    z = heat(view_map.map_figure(g, "foF2", "corrected", g.hours[4])).z
    assert np.isnan(np.asarray(z, float)[:10]).all()


@pytest.mark.parametrize("param", ["foF2", "hmF2"])
def test_m9_summary_sentence(grid, param):  # M9
    if param == "hmF2":          # May 2024 hmF2 is never corrected: use quiet days
        grid = core.global_grid(core.FEATURED[4])
    h = grid.hours[40]
    d = view_map.layer_at(grid, param, "difference", h)
    assert (d[np.isfinite(d)] != 0).any()
    w = np.cos(np.deg2rad(grid.lat))[:, None] * np.ones_like(d)
    ok = np.isfinite(d)
    mean = (d[ok] * w[ok]).sum() / w[ok].sum()
    i, j = np.unravel_index(np.nanargmax(np.abs(d)), d.shape)
    dec = style.DECIMALS[param]

    def num(v):
        return (MINUS if round(v, dec) < 0 else "") + f"{abs(v):.{dec}f} {style.unit(param)}"
    want = (f"Area-weighted mean change {num(mean)}; largest {num(d[i, j])} at "
            f"{style.fmt_place(grid.lat[i], grid.lon[j])}.")
    assert view_map.summary_sentence(grid, param, h) == want
    assert "-" not in want.split("change", 1)[1]        # real minus signs only


def test_m12_negative_caption(grid, neg_hour):  # M12
    z = view_map.layer_at(grid, "foF2", "corrected", neg_hour)
    n = int((z < 0).sum())
    i, j = np.unravel_index(np.argmin(z), z.shape)
    note = view_map.negative_note(grid, "foF2", "corrected", neg_hour)
    assert note == (f"{n} cells show foF2 below 0 MHz, which is not physical: the correction "
                    f"extrapolates where there are no ionosondes (lowest {MINUS}{abs(z[i, j]):.2f} MHz "
                    f"at {style.fmt_place(grid.lat[i], grid.lon[j])}).")
    assert grid.lat[i] < -50                        # southern polar
    # not clipped
    h = heat(view_map.map_figure(grid, "foF2", "corrected", neg_hour))
    assert np.nanmin(np.asarray(h.z, float)) == pytest.approx(z.min())
    assert np.nanmin(np.asarray(h.z, float)) < 0


def test_m12_no_caption_elsewhere(grid, neg_hour):  # M12
    assert view_map.negative_note(grid, "foF2", "difference", neg_hour) is None
    assert view_map.negative_note(grid, "hmF2", "corrected", neg_hour) is None
    assert view_map.negative_note(grid, "foF2", "corrected", grid.hours[0]) is None


def test_hour_line(grid):  # M-support: Kp and Dst above the map
    h = grid.hours[40]
    s = core.hour_summary(h)
    line = view_map.hour_line(h, s)
    assert style.fmt_hour(h) in line and f"Kp {s['kp']:.1f}" in line and "nT" in line


def test_page_smoke():  # smoke: the map tab renders through main.py
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "src", "iricoeff", "app", "main.py"),
                           default_timeout=120).run()
    assert not at.exception
    assert at.radio(key="map_layer").value == "difference"
    assert at.checkbox(key="map_stations").value is True
    at.radio(key="map_layer").set_value("corrected").run()
    at.checkbox(key="map_stations").set_value(False).run()
    assert not at.exception


def test_m13_hmf2_input_missing_note():  # M13
    g = core.global_grid(core.check_period("2011-01-02", 1))
    h = pd.Timestamp("2011-01-02 05:00")
    s = core.hour_summary(h)
    assert s["f107_81"] < core.HMF2_LIMIT and not s["hmf2_corrected"]
    assert not g.hmf2_corrected[g.hours.get_loc(h)]
    assert view_map.hmf2_note(g, "hmF2", h, s) == \
        "hmF2 not corrected this hour: an input is missing."


def test_m9_zero_difference_sentence(grid):  # M9
    i = _fallback_index(grid)
    assert not (grid.values["hmF2"]["difference"][i][np.isfinite(
        grid.values["hmF2"]["difference"][i])] != 0).any()
    assert view_map.summary_sentence(grid, "hmF2", grid.hours[i]) == \
        "No change this hour: the corrected hmF2 equals PyIRI's."


# ================================================================ round 2

from iricoeff.app import geo  # noqa: E402

AT_APP = os.path.join(ROOT, "src", "iricoeff", "app", "main.py")


def _with_nan_hour(grid, k):
    vals = {p: {kk: v.copy() for kk, v in d.items()} for p, d in grid.values.items()}
    for p in vals:
        for kk in vals[p]:
            vals[p][kk][k] = np.nan
    return dataclasses.replace(grid, values=vals)


def _expected_sentence(grid, param, h, layer, word):
    d = view_map.layer_at(grid, param, layer, h)
    ok = np.isfinite(d)
    w = np.cos(np.deg2rad(grid.lat))[:, None] * np.ones_like(d)
    mean = (d[ok] * w[ok]).sum() / w[ok].sum()
    i, j = np.unravel_index(np.nanargmax(np.abs(d)), d.shape)
    dec = style.DECIMALS[param]

    def num(v):
        return (MINUS if round(v, dec) < 0 else "") + f"{abs(v):.{dec}f} {style.unit(param)}"
    return (f"Area-weighted mean {word} {num(mean)}; largest {num(d[i, j])} at "
            f"{style.fmt_place(grid.lat[i], grid.lon[j])}.")


# ---------------------------------------------------------------- M14 spread layer

@pytest.mark.parametrize("param", ["foF2", "hmF2"])
def test_m14_spread_scale_from_zero_with_unit(grid, param):  # M14
    h = heat(view_map.map_figure(grid, param, "spread", grid.hours[30]))
    lo, hi = core.color_range(grid, param, "spread")
    assert (h.zmin, h.zmax) == (lo, hi) and lo == 0.0 and h.zmid is None
    assert h.colorbar.title.text == f"Spread {param} ({style.unit(param)})"
    assert stops(h) == ref_scale(style.SPREAD_SCALE)
    # Magma's own stops, with none on Streamlit's placeholder colours #000001-#000040
    from plotly import colors
    magma = colors.get_colorscale("Magma")
    assert [a for a, _ in stops(h)] == [float(a) for a, _ in magma]
    assert stops(h)[-1][1] == magma[-1][1] and stops(h)[0][1] != "#000004"
    assert not any(c.lower() in {f"#0000{k:02x}" for k in range(1, 0x41)} for _, c in stops(h))
    anim = heat(view_map.animation_figure(grid, param, "spread", grid.hours[30])).marker
    assert stops(anim) == stops(h)            # the animated figure carries the same list
    assert (anim.cmin, anim.cmax) == (lo, hi)
    z = np.asarray(h.z, float)
    want = grid.values[param]["spread"][30]
    assert np.array_equal(np.isnan(z), np.isnan(want)) and np.allclose(z, want, equal_nan=True)


def test_m14_spread_sentence(grid):  # M14
    h = grid.hours[30]
    s = view_map.summary_sentence(grid, "foF2", h, "spread")
    assert s == _expected_sentence(grid, "foF2", h, "spread", "spread")
    assert s.startswith("Area-weighted mean spread ") and "change" not in s
    # the other layers keep the difference sentence
    for kind in ("pyiri", "corrected", "difference"):
        assert view_map.summary_sentence(grid, "foF2", h, kind) == \
            _expected_sentence(grid, "foF2", h, "difference", "change")


def test_m14_zero_spread_sentence_in_limit_hours(grid):  # M14
    i = _fallback_index(grid)
    assert not grid.hmf2_corrected[i]
    assert view_map.summary_sentence(grid, "hmF2", grid.hours[i], "spread") == \
        "No spread this hour: the corrected hmF2 equals PyIRI's for every network."


def test_m14_spread_has_no_negative_caption_and_missing_note(grid, neg_hour):  # M14
    assert view_map.negative_note(grid, "foF2", "spread", neg_hour) is None
    assert view_map.negative_note(grid, "foF2", "pyiri", neg_hour) is None or \
        (grid.values["foF2"]["pyiri"][grid.hours.get_loc(neg_hour)] < 0).any()
    g = _with_nan_hour(grid, 4)
    assert view_map.missing_note(g, "foF2", "spread", g.hours[4]).startswith(
        "No values for this hour: PyIRI cannot run")
    assert view_map.summary_sentence(g, "foF2", g.hours[4], "spread") is None


# ---------------------------------------------------------------- M15 overlays

OVERLAY_NAMES = [f"{view_map.DIP_EQUATOR_NAME} halo", view_map.DIP_EQUATOR_NAME,
                 f"{view_map.TERMINATOR_NAME} halo", view_map.TERMINATOR_NAME,
                 view_map.SUN_NAME]


def test_m15_overlays_present_with_checkbox(grid):  # M15
    h = grid.hours[20]
    fig = view_map.map_figure(grid, "foF2", "difference", h, True, True)
    n = names(fig)
    for name in OVERLAY_NAMES:
        assert name in n
    # over the heatmap and coastlines, under the cells and stations
    pos = [n.index(x) for x in OVERLAY_NAMES]
    assert pos == sorted(pos) and pos[0] > n.index("Coastlines")
    assert pos[-1] < n.index(view_map.CELLS_NAME) < n.index("Stations")
    # legend: exactly the spec's two names, below the map
    legend = [t.name for t in fig.data if t.type == "scatter" and t.showlegend is not False]
    assert legend == ["Magnetic equator (IGRF, 300 km)", "Day/night line"]
    assert fig.layout.showlegend is True and fig.layout.legend.y < 0
    # each line over a halo, distinct from the coastlines and from each other
    for name, colour in ((view_map.TERMINATOR_NAME, style.TERMINATOR),
                         (view_map.DIP_EQUATOR_NAME, style.DIP_EQUATOR)):
        line, halo = trace(fig, name), trace(fig, f"{name} halo")
        assert line.line.color == colour and halo.line.color == style.HALO
        assert halo.line.width > line.line.width and line.hoverinfo == "skip"
        x = np.asarray(line.x, float)
        f = np.isfinite(x)
        assert np.all(np.abs(np.diff(x)[f[1:] & f[:-1]]) <= 180)     # no wrap jump
    assert trace(fig, view_map.TERMINATOR_NAME).line.dash != \
        trace(fig, view_map.DIP_EQUATOR_NAME).line.dash
    # geometry from geo
    tx, ty = geo.terminator(h, n=view_map.TERMINATOR_POINTS)
    t = trace(fig, view_map.TERMINATOR_NAME)
    np.testing.assert_allclose(np.asarray(t.x, float), tx, atol=1e-4)
    np.testing.assert_allclose(np.asarray(t.y, float), ty, atol=1e-4)
    dx, dy = geo.dip_equator(grid.hours[0])
    d = trace(fig, view_map.DIP_EQUATOR_NAME)
    np.testing.assert_array_equal(np.asarray(d.x, float), dx)
    np.testing.assert_array_equal(np.asarray(d.y, float), dy)
    # the magnetic equator is the period's first hour's, whatever the hour shown
    d2 = trace(view_map.map_figure(grid, "foF2", "difference", grid.hours[-1], True, True),
               view_map.DIP_EQUATOR_NAME)
    np.testing.assert_array_equal(np.asarray(d2.y, float), dy)


def test_m15_subsolar_hover(grid):  # M15
    h = grid.hours[20]
    sun = trace(view_map.map_figure(grid, "foF2", "difference", h, True, True), view_map.SUN_NAME)
    lat, lon = geo.subsolar_point(h)
    assert list(sun.x) == [lon] and list(sun.y) == [lat]
    assert sun.text[0] == f"Subsolar point {style.fmt_place(lat, lon)}"
    import re
    assert re.fullmatch(r"Subsolar point \d+\.\d°[NS] \d+\.\d°[EW]", sun.text[0])
    assert sun.hovertemplate == "%{text}<extra></extra>"
    assert sun.marker.color == style.SUN


@pytest.mark.parametrize("kind", ["difference", "spread", "corrected"])
def test_m15_overlays_absent_without_checkbox(grid, kind):  # M15 (and both colour scales)
    on = view_map.map_figure(grid, "foF2", kind, grid.hours[20], True, True)
    off = view_map.map_figure(grid, "foF2", kind, grid.hours[20], True, False)
    assert not set(OVERLAY_NAMES) & set(names(off))
    assert off.layout.showlegend is False
    assert set(OVERLAY_NAMES) <= set(names(on))



@pytest.mark.parametrize("kind", list(core.KINDS))
def test_m15_dip_equator_colour_per_layer(grid, kind):  # M15: readable on every scale
    want = style.DIP_EQUATOR_ON_SPREAD if kind == "spread" else style.DIP_EQUATOR
    assert style.DIP_EQUATOR_ON_SPREAD != style.DIP_EQUATOR
    h = grid.hours[20]
    for fig in (view_map.map_figure(grid, "foF2", kind, h, True, True),
                view_map.animation_figure(grid, "foF2", kind, h, True, True)):
        line = trace(fig, view_map.DIP_EQUATOR_NAME)       # also the legend entry
        assert line.line.color == want and line.showlegend is True
        assert trace(fig, f"{view_map.DIP_EQUATOR_NAME} halo").line.color == style.HALO
        assert line.line.color != trace(fig, view_map.TERMINATOR_NAME).line.color

# ---------------------------------------------------------------- M16 animation

def test_m16_frames_slider_and_start(grid):  # M16
    k = 30
    fig = view_map.animation_figure(grid, "foF2", "difference", grid.hours[k], True, True)
    assert len(fig.frames) == len(grid.hours)
    assert [f.name for f in fig.frames] == [style.fmt_hour(h) for h in grid.hours]
    sl = fig.layout.sliders[0]
    assert sl.active == k
    assert [s.label for s in sl.steps] == [h.strftime("%m-%d %H:%M") for h in grid.hours]
    assert [s.args[0][0] for s in sl.steps] == [f.name for f in fig.frames]
    bars = heat(fig)
    assert bars.type == "bar"
    want = view_map.layer_at(grid, "foF2", "difference", grid.hours[k])
    np.testing.assert_allclose(np.asarray(bars.marker.color, float), want.ravel(), rtol=1e-6,
                               equal_nan=True)
    tx, _ = geo.terminator(grid.hours[k], n=view_map.TERMINATOR_POINTS)
    np.testing.assert_allclose(np.asarray(trace(fig, view_map.TERMINATOR_NAME).x, float), tx,
                               atol=1e-4)
    labels = [b.label for b in fig.layout.updatemenus[0].buttons]
    assert labels == ["▶ Play", "❚❚ Pause", "⏮ From start"]
    # every call that shows a frame redraws (Plotly restyles bar colours only
    # on a redraw; the bar paths are kept, so nothing flashes); Pause does not
    pause = fig.layout.updatemenus[0].buttons[1].args[1]
    calls = [s.args[1] for s in sl.steps] + [b.args[1] for b in fig.layout.updatemenus[0].buttons
                                             if b.label != "❚❚ Pause"]
    assert len(calls) == len(grid.hours) + 2
    assert all(c["frame"]["redraw"] is True for c in calls)
    assert pause["frame"]["redraw"] is False
    assert all(s.method == "animate" for s in sl.steps)
    # no cell selection on the animated figure
    assert view_map.CELLS_NAME not in names(fig)



@pytest.mark.parametrize("where", ["first", "middle", "last"])
def test_m16_play_pause_from_start_args(grid, where):  # M16: Play never wraps
    k = {"first": 0, "middle": 40, "last": len(grid.hours) - 1}[where]
    fig = view_map.animation_figure(grid, "foF2", "difference", grid.hours[k], True, True)
    names = [style.fmt_hour(h) for h in grid.hours]
    play, pause, start = fig.layout.updatemenus[0].buttons
    assert [b.method for b in (play, pause, start)] == ["animate"] * 3
    # Play: the sidebar's hour to the end of the period, from the shown frame
    assert play.label == "▶ Play"
    assert list(play.args[0]) == names[k:]
    assert play.args[1] == {"frame": {"duration": view_map.FRAME_MS, "redraw": True},
                            "fromcurrent": True, "transition": {"duration": 0},
                            "mode": "immediate"}
    # Pause
    assert pause.label == "❚❚ Pause"
    assert list(pause.args[0]) == [None]
    assert pause.args[1] == {"mode": "immediate", "frame": {"duration": 0, "redraw": False},
                             "transition": {"duration": 0}}
    # From start: the whole period, in order, from its first hour
    assert start.label == "⏮ From start"
    assert list(start.args[0]) == names
    assert start.args[1] == {"frame": {"duration": view_map.FRAME_MS, "redraw": True},
                             "fromcurrent": False, "transition": {"duration": 0},
                             "mode": "immediate"}
    assert fig.layout.sliders[0].active == k

def test_m16_frames_update_only_moving_traces(grid):  # M16
    fig = view_map.animation_figure(grid, "foF2", "difference", grid.hours[0], True, True)
    n = names(fig)
    moving = [0, n.index(f"{view_map.TERMINATOR_NAME} halo"), n.index(view_map.TERMINATOR_NAME),
              n.index(view_map.SUN_NAME)]
    for f in fig.frames:
        assert list(f.traces) == moving
        assert [d.type for d in f.data] == ["bar", "scatter", "scatter", "scatter"]
        m = f.data[0].marker
        assert m.cmin is None and m.cmax is None and m.colorscale is None   # range stays fixed
        assert f.data[0].x is None and f.data[0].base is None    # geometry stays fixed
        assert f.data[0].y is None             # no NaN cells move in May: heights stay too
    lo, hi = core.color_range(grid, "foF2", "difference")
    m = heat(fig).marker
    assert (m.cmin, m.cmax, m.cmid) == (lo, hi, 0)
    # frames move the day/night line and the sun
    for k in (0, 12, 50):
        f = fig.frames[k]
        tx, ty = geo.terminator(grid.hours[k], n=view_map.TERMINATOR_POINTS)
        np.testing.assert_allclose(np.asarray(f.data[2].x, float), tx, atol=1e-4)
        np.testing.assert_allclose(np.asarray(f.data[2].y, float), ty, atol=1e-4)
        lat, lon = geo.subsolar_point(grid.hours[k])
        assert f.data[3].x[0] == lon and f.data[3].y[0] == lat
        np.testing.assert_allclose(          # bar colours = the layer at the frame's hour
            np.asarray(f.data[0].marker.color, float),
            view_map.layer_at(grid, "foF2", "difference", grid.hours[k]).ravel(), rtol=1e-6,
            equal_nan=True)
    assert not np.allclose(np.asarray(fig.frames[0].data[2].y, float),
                           np.asarray(fig.frames[12].data[2].y, float), equal_nan=True)
    # without overlays only the cell bars move
    plain = view_map.animation_figure(grid, "foF2", "difference", grid.hours[0], True, False)
    assert all(list(f.traces) == [0] and len(f.data) == 1 for f in plain.frames)


def test_m16_frame_hover_real_minus(grid, neg_hour):  # M16
    fig = view_map.animation_figure(grid, "foF2", "difference", neg_hour, True, True)
    h = heat(fig)
    assert h.hovertemplate == "%{hovertext}: %{customdata} MHz<extra></extra>"
    place = np.asarray(h.hovertext, dtype=object).reshape(grid.lat.size, grid.lon.size)
    assert place[0][0] == style.fmt_place(grid.lat[0], grid.lon[0])
    assert place[5][17] == style.fmt_place(grid.lat[5], grid.lon[17])
    assert h.textposition == "none"
    k = 7
    z = view_map.layer_at(grid, "foF2", "difference", grid.hours[k])
    cd = np.asarray(fig.frames[k].data[0].customdata, dtype=object).reshape(z.shape)
    i, j = np.unravel_index(np.nanargmin(z), z.shape)
    assert z[i, j] < 0 and cd[i, j] == f"{MINUS}{abs(z[i, j]):.2f}"
    i, j = np.unravel_index(np.nanargmax(z), z.shape)
    assert cd[i, j] == f"{z[i, j]:.2f}"
    assert not any("-" in s or "nan" in s for s in cd.ravel())
    assert fig.frames[k].data[0].hovertext is None          # the place text is static
    # a layer without negatives uses Plotly's own number format
    pos = view_map.animation_figure(grid, "hmF2", "pyiri", neg_hour)
    assert heat(pos).hovertemplate == "%{hovertext}: %{marker.color:.1f} km<extra></extra>"
    assert pos.frames[0].data[0].customdata is None


def test_m16_empty_hour_label(grid):  # M16
    g = _with_nan_hour(grid, 4)
    fig = view_map.animation_figure(g, "foF2", "corrected", g.hours[0])
    labels = [s.label for s in fig.layout.sliders[0].steps]
    assert labels[4] == g.hours[4].strftime("%m-%d %H:%M") + " (no values)"
    assert sum(lab.endswith("(no values)") for lab in labels) == 1
    assert np.isnan(np.asarray(fig.frames[4].data[0].marker.color, float)).all()
    # the empty hour's bars have height 0 (blank); every frame then sets heights
    full = view_map.bar_geometry(g)["height"]
    assert (np.asarray(fig.frames[4].data[0].y, float) == 0).all()
    for kk in (0, 3, 5):
        assert np.allclose(np.asarray(fig.frames[kk].data[0].y, float), full)


def test_m16_bar_geometry_overlaps(grid):  # M16: one bar per cell, no seams
    fig = view_map.animation_figure(grid, "foF2", "difference", grid.hours[0], True, True)
    b = heat(fig)
    n = grid.lat.size * grid.lon.size
    LA, LO = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    x, base, y = (np.asarray(v, float) for v in (b.x, b.base, b.y))
    assert x.size == base.size == y.size == n
    step = float(grid.lat[1] - grid.lat[0])
    assert b.width > step and np.allclose(y, b.width)          # square, slightly larger cells
    over = (b.width - step) / 2
    assert 0 < over <= 0.05
    np.testing.assert_allclose(x, LO.ravel(), atol=1e-4)        # centred on the cell
    np.testing.assert_allclose(base + y / 2, LA.ravel(), atol=1e-4)
    np.testing.assert_allclose(base, LA.ravel() - step / 2 - over, atol=1e-4)
    assert b.marker.line.width == 0 and b.showlegend is False
    assert fig.layout.barmode == "overlay" and fig.layout.bargap == 0
    # NaN cells are blank: height 0
    g = _with_nan_hour(grid, 4)
    vals = {p: {kk: v.copy() for kk, v in d.items()} for p, d in g.values.items()}
    vals["foF2"]["corrected"][0, 3, 5] = np.nan
    g = dataclasses.replace(g, values=vals)
    hb = heat(view_map.animation_figure(g, "foF2", "corrected", g.hours[0]))
    yy = np.asarray(hb.y, float).reshape(grid.lat.size, grid.lon.size)
    assert yy[3, 5] == 0 and (np.delete(yy.ravel(), 3 * grid.lon.size + 5) > step).all()


def test_m16_payload_seven_days():  # M16: a 7-day period stays a reasonable size
    import plotly.io as pio
    g = core.global_grid(core.check_period(pd.Timestamp("2024-05-08"), 7))
    fig = view_map.animation_figure(g, "foF2", "difference", g.hours[50], True, True,
                                    (52.5, 2.5))
    assert len(fig.frames) == 168
    size = len(pio.to_json(fig, validate=False).encode())
    assert size < 12e6, size


# ---------------------------------------------------------------- M17 selection

def test_m17_cells_trace_matches_grid(grid):  # M17 support
    fig = view_map.map_figure(grid, "foF2", "difference", grid.hours[0])
    c = trace(fig, view_map.CELLS_NAME)
    x, y = np.asarray(c.x, float), np.asarray(c.y, float)
    assert x.size == grid.lat.size * grid.lon.size
    p = 5 * grid.lon.size + 17
    assert (y[p], x[p]) == (grid.lat[5], grid.lon[17])
    # invisible, and never dimmed or shown by a selection
    assert c.marker.opacity == 0
    assert c.selected.marker.opacity == 0 and c.unselected.marker.opacity == 0
    st_ = trace(fig, "Stations")
    assert st_.selected.marker.opacity == 1 and st_.unselected.marker.opacity == 1


def test_m17_click_cell_box_station_empty(grid):  # M17
    # a clicked cell picks itself
    pt = {"x": float(grid.lon[40]), "y": float(grid.lat[28]), "curve_number": 3,
          "point_index": 28 * grid.lon.size + 40}
    assert view_map.cell_from_points(grid, [pt]) == (grid.lat[28], grid.lon[40])
    # a box: the cell nearest the mean of the selected points
    box = [{"x": float(grid.lon[j]), "y": float(grid.lat[i])}
           for i in (10, 11, 12) for j in (20, 21, 22, 23)]
    mx, my = np.mean([b["x"] for b in box]), np.mean([b["y"] for b in box])
    i = int(np.argmin(np.abs(grid.lat - my)))
    j = int(np.argmin(np.abs(grid.lon - mx)))          # the mean is on an edge: ties go east
    lat, lon = view_map.cell_from_points(grid, box)
    assert lat == grid.lat[i] and abs(lon - mx) <= 2.5 and lon in (grid.lon[j], grid.lon[j + 1])
    # a station picks the cell containing it
    for s in core.stations()[:20]:
        lat, lon = view_map.cell_from_points(grid, [{"x": s.lon, "y": s.lat}])
        assert lat - 2.5 <= s.lat <= lat + 2.5 and lon - 2.5 <= s.lon <= lon + 2.5
    # empty or unusable selections change nothing
    assert view_map.cell_from_points(grid, []) is None
    assert view_map.cell_from_points(grid, None) is None
    assert view_map.cell_from_points(grid, [{"curve_number": 0}]) is None


def test_m17_callback_sets_pickers(grid, monkeypatch):  # M17
    state = {"map_cell_lat": 2.5, "map_cell_lon": 2.5,
             "map_chart": {"selection": {"points": [{"x": -102.5, "y": 42.5}]}}}
    monkeypatch.setattr(view_map.st, "session_state", state)
    view_map._on_select(grid)
    assert (state["map_cell_lat"], state["map_cell_lon"]) == (42.5, -102.5)
    state["map_chart"] = {"selection": {"points": []}}
    view_map._on_select(grid)
    assert (state["map_cell_lat"], state["map_cell_lon"]) == (42.5, -102.5)
    del state["map_chart"]
    view_map._on_select(grid)                                # no raise
    assert (state["map_cell_lat"], state["map_cell_lon"]) == (42.5, -102.5)



def test_m17_static_map_has_selection_enabled():  # M17: on_select wired on the static map
    from streamlit.proto.PlotlyChart_pb2 import PlotlyChart
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(AT_APP, default_timeout=180).run()
    assert not at.exception
    charts = {e.proto.id.rsplit("-", 1)[-1]: e.proto for e in at.tabs[0].get("plotly_chart")}
    assert set(charts) == {"map_chart", "map_cell_chart"}, list(charts)
    # selection_mode is only sent when on_select is not "ignore"
    assert set(charts["map_chart"].selection_mode) == {PlotlyChart.SelectionMode.POINTS,
                                                        PlotlyChart.SelectionMode.BOX}
    assert not charts["map_cell_chart"].selection_mode
    assert "map_chart" in at.session_state         # registered as a widget: selection state
    # no selection on the animated map
    at.toggle(key="map_animate").set_value(True).run()
    assert not at.exception
    protos = [e.proto for e in at.tabs[0].get("plotly_chart")]
    anim = [p for p in protos if p.id.endswith("-map_animation")]
    assert len(anim) == 1 and not anim[0].selection_mode
    assert not any(p.id.endswith("-map_chart") for p in protos)

# ---------------------------------------------------------------- M18 cell chart

def _cell_ij(grid, lat, lon):
    return int(np.argmin(np.abs(grid.lat - lat))), int(np.argmin(np.abs(grid.lon - lon)))


def test_m18_cell_chart_lines_band_marker_title(grid):  # M18
    i, j = _cell_ij(grid, 52.5, 2.5)
    h = grid.hours[30]
    fig = view_map.cell_figure(grid, "foF2", (52.5, 2.5), h)
    assert fig.layout.title.text == "52.5°N 2.5°E"
    py, co = trace(fig, "PyIRI"), trace(fig, "Corrected")
    assert py.line.color == style.PYIRI and co.line.color == style.CORRECTED
    np.testing.assert_array_equal(np.asarray(py.y, float), grid.values["foF2"]["pyiri"][:, i, j])
    np.testing.assert_array_equal(np.asarray(co.y, float),
                                  grid.values["foF2"]["corrected"][:, i, j])
    assert list(pd.DatetimeIndex(co.x)) == list(grid.hours)
    assert py.connectgaps is False and co.connectgaps is False
    band = trace(fig, view_map.BAND_NAME)
    assert band.fill == "toself" and band.hoverinfo == "skip"
    n = len(grid.hours)
    sd = grid.values["foF2"]["spread"][:, i, j]
    c = grid.values["foF2"]["corrected"][:, i, j]
    y = np.array([np.nan if v is None else v for v in band.y], float)
    np.testing.assert_allclose(y[:n], c + sd)
    np.testing.assert_allclose(y[n:2 * n], (c - sd)[::-1])
    marker = [s for s in fig.layout.shapes if s.type == "line"]
    assert len(marker) == 1 and pd.Timestamp(marker[0].x0) == h
    assert style.unit("foF2") in fig.layout.yaxis.title.text
    assert co.text[30] == f"{c[30]:.2f} MHz ± {sd[30]:.2f} MHz"


def test_m18_cell_chart_gaps_and_minus(grid, neg_hour):  # M18
    g = _with_nan_hour(grid, 10)
    z = g.values["foF2"]["corrected"][grid.hours.get_loc(neg_hour)]
    i, j = np.unravel_index(np.nanargmin(z), z.shape)
    fig = view_map.cell_figure(g, "foF2", (g.lat[i], g.lon[j]), neg_hour)
    co = np.asarray(trace(fig, "Corrected").y, float)
    assert np.isnan(co[10]) and np.isfinite(co[9]) and np.isfinite(co[11])   # a gap, not 0
    band = trace(fig, view_map.BAND_NAME)
    assert sum(v is None for v in band.y) == 2           # two runs, split at the gap
    k = grid.hours.get_loc(neg_hour)
    assert trace(fig, "Corrected").text[k].startswith(MINUS)
    assert not any("-" in t or "nan" in t for t in trace(fig, "Corrected").text)
    assert trace(fig, "Corrected").text[10] == "— ± —"


def test_m18_cell_chart_hmf2_limit_shading(grid):  # M18
    f81 = core.driver_series(core.FEATURED[0])["f107_81"].to_numpy()
    fig = view_map.cell_figure(grid, "hmF2", (52.5, 2.5), grid.hours[0], f81)
    want = (~grid.hmf2_corrected) & (f81 > core.HMF2_LIMIT)
    assert want.any()
    runs = view_map.limit_runs(grid.hours, grid.hmf2_corrected,
                               grid.values["hmF2"]["pyiri"][:, 0, 0], f81)
    covered = np.zeros(len(grid.hours), bool)
    for a, b in runs:
        covered[grid.hours.get_loc(a):grid.hours.get_loc(b) + 1] = True
    np.testing.assert_array_equal(covered, want)
    rects = [s for s in fig.layout.shapes if s.type == "rect"]
    assert len(rects) == len(runs) and all(r.fillcolor == style.FALLBACK_FILL for r in rects)
    assert view_map.NOT_CORRECTED_NAME in names(fig)
    assert "157" in view_map.NOT_CORRECTED_NAME
    # foF2, or hmF2 below the limit: nothing shaded
    assert not [s for s in view_map.cell_figure(grid, "foF2", (52.5, 2.5), grid.hours[0]).layout.shapes
                if s.type == "rect"]
    q = core.global_grid(core.FEATURED[4])
    qf = core.driver_series(core.FEATURED[4])["f107_81"].to_numpy()
    assert not [s for s in view_map.cell_figure(q, "hmF2", (2.5, 2.5), q.hours[0], qf).layout.shapes
                if s.type == "rect"]


def test_m18_limit_runs_skip_missing_input():  # M18: missing-input hours are not shaded
    g = core.global_grid(core.check_period("2011-01-02", 1))
    f81 = core.driver_series(core.check_period("2011-01-02", 1))["f107_81"].to_numpy()
    assert not g.hmf2_corrected.all() and (f81 < core.HMF2_LIMIT).all()
    assert view_map.limit_runs(g.hours, g.hmf2_corrected,
                               g.values["hmF2"]["pyiri"][:, 10, 10], f81) == []


# ---------------------------------------------------------------- M19 default cell

@pytest.mark.parametrize("k", [0, 40, 90])
def test_m19_default_cell_largest_difference(grid, k):  # M19
    h = grid.hours[k]
    d = view_map.layer_at(grid, "foF2", "difference", h)
    i, j = np.unravel_index(np.nanargmax(np.abs(d)), d.shape)
    assert view_map.default_cell(grid, "foF2", h) == (grid.lat[i], grid.lon[j])
    assert isinstance(view_map.default_cell(grid, "foF2", h)[0], float)


def test_m19_default_cell_fallbacks(grid):  # M19
    i = _fallback_index(grid)                     # hmF2 limit hour: every difference is 0
    assert view_map.default_cell(grid, "hmF2", grid.hours[i]) == (2.5, 2.5)
    g = _with_nan_hour(grid, 4)                   # no values at all
    assert view_map.default_cell(g, "foF2", g.hours[4]) == (2.5, 2.5)


def test_m19_default_in_limit_hour_through_app():  # M19 + amendment, through the page
    from streamlit.testing.v1 import AppTest
    hour = core.FEATURED[0].start + pd.Timedelta(hours=5)
    at = AppTest.from_file(AT_APP, default_timeout=180)
    at.session_state["param"] = "hmF2"
    at.session_state["hour"] = hour
    at.run()
    assert not at.exception
    assert at.selectbox(key="map_cell_lat").value == 2.5
    assert at.selectbox(key="map_cell_lon").value == 2.5


def test_m19_cell_section_drawn_for_hour_without_values():  # spec amendment
    from streamlit.testing.v1 import AppTest
    import datetime as dt
    at = AppTest.from_file(AT_APP, default_timeout=180)
    at.session_state["period_label"] = "Custom period"      # first run: the default is set here
    at.session_state["custom_start"] = dt.date(2011, 1, 1)
    at.session_state["custom_days"] = 1
    at.run()
    assert not at.exception and not at.error
    tab = at.tabs[0]
    assert any(i.value.startswith("No values for this hour") for i in tab.info)
    assert "One cell through the period" in [s.value for s in tab.subheader]
    assert at.selectbox(key="map_cell_lat").value == 2.5
    assert at.selectbox(key="map_cell_lon").value == 2.5
    assert view_map.CELL_CAPTION in [c.value for c in tab.caption]
    charts = tab.get("plotly_chart")
    assert len(charts) == 1                       # the cell chart, no map


# ---------------------------------------------------------------- M20 outline

def test_m20_selected_cell_outline(grid):  # M20
    fig = view_map.map_figure(grid, "foF2", "difference", grid.hours[0], True, True, (52.5, 2.5))
    n = names(fig)
    line, halo = trace(fig, view_map.SELECTED_NAME), trace(fig, f"{view_map.SELECTED_NAME} halo")
    assert line.line.color == style.SELECTED and halo.line.color == style.HALO
    assert halo.line.width > line.line.width
    assert list(line.x) == [0.0, 5.0, 5.0, 0.0, 0.0]
    assert list(line.y) == [50.0, 50.0, 55.0, 55.0, 50.0]
    # over the overlays and cells, under the stations
    assert n.index(view_map.SUN_NAME) < n.index(view_map.CELLS_NAME) \
        < n.index(f"{view_map.SELECTED_NAME} halo") < n.index(view_map.SELECTED_NAME) \
        < n.index("Stations")
    # any point picks the cell containing it
    other = trace(view_map.map_figure(grid, "foF2", "difference", grid.hours[0], cell=(-88, 179)),
                  view_map.SELECTED_NAME)
    assert min(other.x) == 175.0 and max(other.x) == 180.0
    assert min(other.y) == -90.0 and max(other.y) == -85.0
    assert view_map.SELECTED_NAME not in names(
        view_map.map_figure(grid, "foF2", "difference", grid.hours[0]))


def test_page_smoke_round2():  # smoke: spread, overlays off, animation, cell pickers
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(AT_APP, default_timeout=180).run()
    assert not at.exception
    assert at.checkbox(key="map_overlays").value is True
    assert at.toggle(key="map_animate").value is False
    at.radio(key="map_layer").set_value("spread").run()
    at.checkbox(key="map_overlays").set_value(False).run()
    at.toggle(key="map_animate").set_value(True).run()
    assert not at.exception
    assert view_map.ANIMATION_CAPTION in [c.value for c in at.tabs[0].caption]
    at.selectbox(key="map_cell_lat").set_value(-42.5).run()
    at.selectbox(key="map_cell_lon").set_value(17.5).run()
    assert not at.exception and not at.error
