"""Global map view: figure and text builders (matrix rows M1 to M9, M12).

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
    return [(p, k) for p in ("foF2", "hmF2") for k in ("pyiri", "corrected", "difference")]


def heat(fig):
    return fig.data[0]


@pytest.mark.parametrize("param,kind", kinds())
def test_m1_one_heatmap_with_unit_title(grid, param, kind):  # M1
    fig = view_map.map_figure(grid, param, kind, grid.hours[10])
    assert [t.type for t in fig.data].count("heatmap") == 1
    title = heat(fig).colorbar.title.text
    assert style.unit(param) in title
    assert title.startswith("Δ") == (kind == "difference")
    assert np.array_equal(heat(fig).x, grid.lon) and np.array_equal(heat(fig).y, grid.lat)
    assert fig.layout.xaxis.range == (-180, 180) and fig.layout.yaxis.range == (-90, 90)
    assert fig.layout.yaxis.scaleanchor == "x"


@pytest.mark.parametrize("kind,scale,mid", [("pyiri", style.SEQUENTIAL, None),
                                            ("corrected", style.SEQUENTIAL, None),
                                            ("difference", style.DIVERGING, 0)])
def test_m2_colour_scale(grid, kind, scale, mid):  # M2
    h = heat(view_map.map_figure(grid, "foF2", kind, grid.hours[3]))
    assert h.colorscale is not None
    assert h.zmid == mid
    fig = view_map.map_figure(grid, "foF2", kind, grid.hours[3])
    expected = {style.SEQUENTIAL: "Viridis", style.DIVERGING: "RdBu_r"}[scale]
    from plotly import colors
    ref = colors.get_colorscale(expected)
    assert [tuple(c) for c in fig.data[0].colorscale][0][1] == ref[0][1]
    assert [tuple(c) for c in fig.data[0].colorscale][-1][1] == ref[-1][1]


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


def test_m6_hover_format(grid):  # M6
    z = view_map.layer_at(grid, "foF2", "corrected", grid.hours[5])
    fig = view_map.map_figure(grid, "foF2", "corrected", grid.hours[5])
    text = heat(fig).text
    assert heat(fig).hovertemplate == "%{text}<extra></extra>"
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
    text = heat(view_map.map_figure(g, "foF2", "corrected", g.hours[0])).text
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
