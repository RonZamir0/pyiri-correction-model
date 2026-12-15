"""Black-box tests of the round-2 viewer features, written from docs/app-spec.md.

Rows F1 to F3 of docs/app-test-matrix.md, plus the AppTest parts of M14, M15,
M16, M18, M19, K1 and K3. The page is driven through
``streamlit.testing.v1.AppTest``; expected values come from ``core`` (public
data layer) and from ``results/<years>/summary.json``, never from the views.
"""
import base64
import datetime as dt
import json
import os
import re

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from iricoeff.app import core

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP = os.path.join(ROOT, "src", "iricoeff", "app", "main.py")
HAVE_DRIVERS = os.path.exists(os.path.join(ROOT, "data", "drivers.parquet"))
needs_drivers = pytest.mark.skipif(not HAVE_DRIVERS, reason="data/drivers.parquet not present")

CUSTOM = "Custom period"
MAP, STATION, SKILL, DRIVERS = 0, 1, 2, 3          # tab positions
MAY, OCT, SEP17, MAR15, QUIET = (core.FEATURED[i] for i in range(5))
MINUS = "−"


# ---------------------------------------------------------------- helpers

def fresh(**state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def ok(at: AppTest, allow_errors: int = 0) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.error) == allow_errors, [e.value for e in at.error]


def texts(block) -> list[str]:
    out = []
    for kind in ("title", "header", "subheader", "markdown", "caption", "text", "info",
                 "warning", "error", "success", "code"):
        out += [str(e.value) for e in getattr(block, kind)]
    for m in block.metric:
        out += [str(m.label), str(m.value), str(m.delta)]
    return out


def tab_text(at: AppTest, i: int) -> str:
    return "\n".join(texts(at.tabs[i]))


def charts(block) -> list[dict]:
    return [json.loads(e.proto.spec) for e in block.get("plotly_chart")]


def _decode(a):
    if isinstance(a, dict) and "bdata" in a:
        return np.frombuffer(base64.b64decode(a["bdata"]), dtype=np.dtype(a["dtype"])).astype(float)
    return a


def y_arrays(fig: dict) -> list[np.ndarray]:
    out = []
    for tr in fig.get("data", []):
        y = _decode(tr.get("y"))
        if y is not None:
            out.append(np.array([np.nan if v is None else v for v in y], dtype=float))
    return out


def fig_strings(fig: dict) -> list[str]:
    layout = {k: v for k, v in fig.get("layout", {}).items() if k != "template"}
    out = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k not in ("bdata", "x", "y", "z", "lat", "lon", "customdata"):
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and len(o) < 300:
            out.append(o)

    walk(layout)
    walk(list(fig.get("data", [])))
    return out


def all_fig_strings(block) -> list[str]:
    return [s for f in charts(block) for s in fig_strings(f)]


def matches(fig: dict, expected: np.ndarray) -> bool:
    exp = np.asarray(expected, dtype=float)
    for y in y_arrays(fig):
        if y.shape == exp.shape and np.array_equal(np.isnan(y), np.isnan(exp)) and \
                np.allclose(y, exp, equal_nan=True, rtol=1e-4, atol=1e-4):
            return True
    return False


def widget(at: AppTest, key: str):
    """The widget with this key, whatever its kind (None if not drawn)."""
    for kind in ("radio", "checkbox", "toggle", "selectbox", "select_slider",
                 "date_input", "number_input"):
        try:
            w = getattr(at, kind)(key=key)
        except Exception:                                       # noqa: BLE001 (not found)
            continue
        if w is not None:
            return w
    return None


def choose(at: AppTest, key: str, value) -> AppTest:
    """Set the widget `key` to `value` (the raw option value) and rerun."""
    w = widget(at, key)
    assert w is not None, f"widget {key!r} not drawn"
    w.set_value(value)
    return at.run()


def set_hour(at: AppTest, t) -> AppTest:
    return at.select_slider(key="hour").set_value(pd.Timestamp(t)).run()


def set_period(at: AppTest, label: str) -> AppTest:
    return at.selectbox(key="period_label").set_value(label).run()


def set_custom(at: AppTest, start, days: int) -> AppTest:
    at = set_period(at, CUSTOM)
    at.date_input(key="custom_start").set_value(pd.Timestamp(start).date())
    at.number_input(key="custom_days").set_value(days)
    return at.run()


def fmt_lat(v: float) -> str:
    return f"{abs(v):.1f}°{'N' if v >= 0 else 'S'}"


def fmt_lon(v: float) -> str:
    return f"{abs(v):.1f}°{'E' if v >= 0 else 'W'}"


def summary_entry(years: str, param: str, readout: str, model: str) -> tuple[float, int, int]:
    """(share_removed, beats_pyiri, scored) from results/<years>/summary.json."""
    with open(os.path.join(ROOT, "results", years, "summary.json")) as f:
        s = json.load(f)["summary"][param][readout]
    group, name = ("seen", "model") if model == "seen" else ("new site", "model_new_site")
    return s[group][name]["share_removed"], s[group][name]["beats_pyiri"], s[group]["scored"]


def readouts_in_file(years: str, param: str = "foF2") -> list[str]:
    with open(os.path.join(ROOT, "results", years, "summary.json")) as f:
        return list(json.load(f)["summary"][param])


def expected_x(share: float) -> str:
    x = f"{abs(share * 100):.1f}"
    return (MINUS + x) if share < 0 and float(x) != 0 else x


SENTENCE = re.compile(r"At the median station the model removes (\S+?)% of PyIRI's error; "
                      r"it beats PyIRI at (\d+) of (\d+) stations scored")


def skill_sentence(at: AppTest) -> tuple[str, int, int]:
    m = SENTENCE.search(tab_text(at, SKILL))
    assert m, tab_text(at, SKILL)[:600]
    return m.group(1), int(m.group(2)), int(m.group(3))


def largest_abs_cell(period, param, hour) -> tuple[float, float] | None:
    grid = core.global_grid(period)
    h = list(grid.hours).index(pd.Timestamp(hour))
    d = np.asarray(grid.values[param]["difference"][h], dtype=float)
    if not (np.isfinite(d) & (d != 0)).any():
        return None
    i, j = np.unravel_index(np.nanargmax(np.abs(np.where(np.isfinite(d), d, np.nan))), d.shape)
    return float(grid.lat[i]), float(grid.lon[j])


# ---------------------------------------------------------------- F1, F3

@needs_drivers
def test_four_tabs_in_order():                                               # F1
    at = fresh()
    ok(at)
    assert [t.label for t in at.tabs] == ["Global map", "Station", "Station skill", "Space weather"]


@needs_drivers
def test_skill_sentence_same_for_every_period():                             # F3
    at = fresh()
    ok(at)
    first = skill_sentence(at)
    for label in (QUIET.label, SEP17.label):
        at = set_period(at, label)
        ok(at)
        assert skill_sentence(at) == first, label
    at = set_custom(at, "2024-05-10", 2)
    ok(at)
    assert skill_sentence(at) == first


# ---------------------------------------------------------------- F2

@needs_drivers
def test_round2_widget_state_survives_invalid_custom_period():               # F2
    at = set_custom(fresh(), "2024-05-10", 3)
    ok(at)
    grid = core.global_grid(core.check_period(pd.Timestamp("2024-05-10"), 3))
    lat, lon = float(grid.lat[10]), float(grid.lon[20])
    other = [r for r in readouts_in_file("validation") if r.startswith("new site")][0]
    wanted = {"map_layer": "spread", "map_overlays": False, "map_animate": True,
              "map_cell_lat": lat, "map_cell_lon": lon,
              "skill_years": "validation", "skill_model": "unseen", "skill_readout": other}
    for k in ("map_layer", "map_overlays", "map_animate"):
        at = choose(at, k, wanted[k])
    at = choose(at, "map_cell_lat", lat)
    at = choose(at, "map_cell_lon", lon)
    at = choose(at, "skill_years", "validation")
    at = choose(at, "skill_model", "unseen")
    at = choose(at, "skill_readout", other)
    ok(at)
    for k, v in wanted.items():
        assert at.session_state[k] == v, k

    _, last = core.driver_range()
    at.date_input(key="custom_start").set_value(last.date())
    at.number_input(key="custom_days").set_value(7)
    at.run()
    assert not at.exception and len(at.error) == 1 and len(at.tabs) == 0
    for k, v in wanted.items():
        assert at.session_state[k] == v, f"{k} lost while the period is invalid"

    at.date_input(key="custom_start").set_value(dt.date(2024, 5, 10))
    at.number_input(key="custom_days").set_value(3)
    at.run()
    ok(at)
    for k, v in wanted.items():
        assert at.session_state[k] == v, f"{k} lost after recovering"
        assert widget(at, k).value == v, f"{k} widget shows another value"


# ---------------------------------------------------------------- M14

@needs_drivers
def test_spread_layer_is_selectable_and_summarised():                        # M14
    at = fresh()
    ok(at)
    radio = at.radio(key="map_layer")
    assert radio.value == "difference"
    assert len(radio.options) == 4 and "Network spread" in radio.options
    at = choose(at, "map_layer", "spread")
    ok(at)
    text = tab_text(at, MAP)
    assert text.count("Area-weighted mean spread") == 1, text[:600]
    assert re.search(r"Area-weighted mean spread \d+\.\d+ \S+; largest \d+\.\d+ \S+ at ", text)
    assert "mean change" not in text


@needs_drivers
def test_spread_sentence_zero_spread_in_hmf2_limit_hours():                  # M14
    hour = MAY.start + pd.Timedelta(hours=5)
    assert not core.hour_summary(hour)["hmf2_corrected"]
    at = fresh()
    at = choose(at, "param", "hmF2")
    at = choose(at, "map_layer", "spread")
    at = set_hour(at, hour)
    ok(at)
    text = tab_text(at, MAP)
    assert "No spread this hour: the corrected hmF2 equals PyIRI's for every network." in text
    assert "Area-weighted mean spread" not in text


@needs_drivers
def test_spread_colour_range_starts_at_zero():                               # M14
    at = choose(fresh(), "map_layer", "spread")
    ok(at)
    lo, hi = core.color_range(core.global_grid(MAY), "foF2", "spread")
    assert lo == 0.0 and hi > 0
    found = {}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("zmin", "zmax", "cmin", "cmax") and isinstance(v, (int, float)):
                    found.setdefault(k[1:], set()).add(float(v))
                elif k not in ("x", "y", "z", "customdata"):
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for f in charts(at.tabs[MAP]):
        walk(f)
    assert found, "no colour range found in the map figure"
    assert 0.0 in found.get("min", set()), found
    assert any(abs(v - hi) < 1e-6 * max(1, hi) for v in found.get("max", set())), (found, hi)


# ---------------------------------------------------------------- M15, M16

@needs_drivers
def test_overlays_checkbox_default_on_and_legend_names():                    # M15
    at = fresh()
    ok(at)
    assert widget(at, "map_overlays").value is True
    names = all_fig_strings(at.tabs[MAP])
    assert "Day/night line" in names
    assert "Magnetic equator (IGRF, 300 km)" in names
    assert any(s.startswith("Subsolar point ") for s in names)
    at = choose(at, "map_overlays", False)
    ok(at)
    names = all_fig_strings(at.tabs[MAP])
    assert "Day/night line" not in names
    assert not any("Magnetic equator" in s for s in names)
    assert not any(s.startswith("Subsolar point") for s in names)


@needs_drivers
def test_animate_default_off_and_on_gives_one_frame_per_hour():              # M16
    at = fresh()
    ok(at)
    assert widget(at, "map_animate").value is False
    assert "The animation plays in your browser" not in tab_text(at, MAP)
    at = choose(at, "map_animate", True)
    ok(at)
    assert ("The animation plays in your browser; the hour line, notes and summary on this "
            "page follow the sidebar's hour.") in tab_text(at, MAP)
    frames = [len(f.get("frames", [])) for f in charts(at.tabs[MAP])]
    assert MAY.hours.size in frames, frames
    assert widget(at, "map_cell_lat") is not None and widget(at, "map_cell_lon") is not None


# ---------------------------------------------------------------- M19, M18

@needs_drivers
@pytest.mark.parametrize("param,offset", [("foF2", 0), ("foF2", 40), ("hmF2", 60)])
def test_default_cell_is_largest_absolute_difference(param, offset):         # M19
    hour = MAY.start + pd.Timedelta(hours=offset)
    expected = largest_abs_cell(MAY, param, hour)
    if expected is None:                                  # no finite non-zero difference (hmF2 limit hour)
        expected = (2.5, 2.5)
    at = fresh(param=param, hour=hour)
    ok(at)
    assert at.selectbox(key="map_cell_lat").value == pytest.approx(expected[0])
    assert at.selectbox(key="map_cell_lon").value == pytest.approx(expected[1])


@needs_drivers
def test_default_cell_when_hour_has_no_values():                             # M19
    at = fresh(period_label=CUSTOM, custom_start=dt.date(2011, 1, 1), custom_days=1)
    ok(at)
    assert at.selectbox(key="map_cell_lat").value == pytest.approx(2.5)
    assert at.selectbox(key="map_cell_lon").value == pytest.approx(2.5)


@needs_drivers
def test_default_cell_is_set_once_per_session():                             # M19
    at = fresh()
    first = (at.selectbox(key="map_cell_lat").value, at.selectbox(key="map_cell_lon").value)
    at = set_hour(at, MAY.start + pd.Timedelta(hours=50))
    ok(at)
    assert (at.selectbox(key="map_cell_lat").value, at.selectbox(key="map_cell_lon").value) == first


@needs_drivers
def test_cell_pickers_labels_and_choices_drive_section_and_chart():          # M18
    at = fresh()
    ok(at)
    grid = core.global_grid(MAY)
    lat_box, lon_box = at.selectbox(key="map_cell_lat"), at.selectbox(key="map_cell_lon")
    assert len(lat_box.options) == grid.lat.size and len(lon_box.options) == grid.lon.size
    assert fmt_lat(52.5) in lat_box.options and fmt_lon(2.5) in lon_box.options
    assert "One cell through the period" in tab_text(at, MAP)
    assert ("Click a cell on the map, or pick one here. The band is ±1 standard deviation "
            "across the model's five networks.") in tab_text(at, MAP)

    i, j = int(np.argmin(abs(grid.lat - 52.5))), int(np.argmin(abs(grid.lon - 2.5)))
    at = choose(at, "map_cell_lat", float(grid.lat[i]))
    at = choose(at, "map_cell_lon", float(grid.lon[j]))
    ok(at)
    assert f"{fmt_lat(grid.lat[i])} {fmt_lon(grid.lon[j])}" in all_fig_strings(at.tabs[MAP])
    figs = charts(at.tabs[MAP])
    for kind in ("pyiri", "corrected"):
        series = np.asarray(grid.values["foF2"][kind][:, i, j], dtype=float)
        assert any(matches(f, series) for f in figs), kind

    i2, j2 = 3, 7
    at = choose(at, "map_cell_lat", float(grid.lat[i2]))
    at = choose(at, "map_cell_lon", float(grid.lon[j2]))
    ok(at)
    assert f"{fmt_lat(grid.lat[i2])} {fmt_lon(grid.lon[j2])}" in all_fig_strings(at.tabs[MAP])
    series = np.asarray(grid.values["foF2"]["corrected"][:, i2, j2], dtype=float)
    assert any(matches(f, series) for f in charts(at.tabs[MAP]))


# ---------------------------------------------------------------- K1

@needs_drivers
def test_skill_controls_defaults():                                          # K1
    at = fresh()
    ok(at)
    assert at.radio(key="skill_years").value == "test"
    assert at.radio(key="skill_model").value == "seen"
    assert at.selectbox(key="skill_readout").value == "all"


@needs_drivers
def test_skill_new_site_readouts_only_for_unseen():                          # K1
    at = fresh()
    seen_opts = list(at.selectbox(key="skill_readout").options)
    assert seen_opts and not any(o.startswith("new site") for o in seen_opts), seen_opts
    assert len(seen_opts) == len([r for r in readouts_in_file("test")
                                  if not r.startswith("new site")])
    at = choose(at, "skill_model", "unseen")
    ok(at)
    unseen_opts = list(at.selectbox(key="skill_readout").options)
    assert any(o.startswith("new site, ") for o in unseen_opts), unseen_opts
    assert len(unseen_opts) == len(readouts_in_file("test"))


@needs_drivers
def test_skill_stored_new_site_readout_resets_to_all_for_seen():             # K1
    at = choose(fresh(), "skill_model", "unseen")
    at = choose(at, "skill_readout", "new site, under 500 km")
    ok(at)
    assert at.selectbox(key="skill_readout").value == "new site, under 500 km"
    at = choose(at, "skill_model", "seen")
    ok(at)
    assert at.selectbox(key="skill_readout").value == "all"
    assert not any(o.startswith("new site") for o in at.selectbox(key="skill_readout").options)


# ---------------------------------------------------------------- K3

@needs_drivers
@pytest.mark.parametrize("years,model,readout,param", [
    ("test", "seen", "all", "foF2"),
    ("test", "unseen", "all", "foF2"),
    ("test", "unseen", "new site, under 500 km", "foF2"),
    ("test", "seen", "storms", "foF2"),
    ("validation", "seen", "all", "foF2"),
    ("validation", "unseen", "new site, over 1500 km", "foF2"),
    ("test", "seen", "night", "hmF2"),
])
def test_skill_sentence_equals_summary_json(years, model, readout, param):   # K3
    at = fresh(param=param)
    if years != "test":
        at = choose(at, "skill_years", years)
    if model != "seen":
        at = choose(at, "skill_model", model)
    if readout != "all":
        at = choose(at, "skill_readout", readout)
    ok(at)
    share, beats, scored = summary_entry(years, param, readout, model)
    assert skill_sentence(at) == (expected_x(share), beats, scored)


@needs_drivers
def test_skill_tab_hmf2_parameter_follows_sidebar():                         # K3
    at = fresh()
    foF2 = skill_sentence(at)
    at = choose(at, "param", "hmF2")
    ok(at)
    share, beats, scored = summary_entry("test", "hmF2", "all", "seen")
    got = skill_sentence(at)
    assert got == (expected_x(share), beats, scored)
    assert got != foF2


@needs_drivers
def test_skill_sentence_uses_real_minus_sign_when_negative():                # K3
    """Scan the results for a negative share and check the app prints U+2212."""
    for years in ("test", "validation"):
        for param in ("foF2", "hmF2"):
            for readout in readouts_in_file(years, param):
                model = "unseen" if readout.startswith("new site") else "seen"
                share, _, scored = summary_entry(years, param, readout, model)
                if share < -0.0005 and scored:
                    at = fresh(param=param)
                    if years != "test":
                        at = choose(at, "skill_years", years)
                    if model != "seen":
                        at = choose(at, "skill_model", model)
                    at = choose(at, "skill_readout", readout)
                    x, _, _ = skill_sentence(at)
                    assert x.startswith(MINUS) and "-" not in x
                    return
    pytest.skip("no negative error-removed share in the released results")
