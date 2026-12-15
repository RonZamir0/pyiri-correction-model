"""Black-box tests of the whole viewer page, written from docs/app-spec.md.

Rows A1 to A11 of docs/app-test-matrix.md, plus the AppTest parts of M7, M8,
M12, S1, S5, S6, S10 and D6, plus a few things the spec promises that a user
would notice (tab order, units, no literal "nan"). The page is driven through
``streamlit.testing.v1.AppTest``; expected values come from ``core`` and
``style`` (the data layer is the oracle), never from the views.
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

from iricoeff.app import core, style

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP = os.path.join(ROOT, "src", "iricoeff", "app", "main.py")
HAVE_DRIVERS = os.path.exists(os.path.join(ROOT, "data", "drivers.parquet"))
HAVE_LABELS = os.path.isdir(os.path.join(ROOT, "data", "labels"))
needs_drivers = pytest.mark.skipif(not HAVE_DRIVERS, reason="data/drivers.parquet not present")
needs_labels = pytest.mark.skipif(not (HAVE_DRIVERS and HAVE_LABELS),
                                  reason="data/labels not present")

CUSTOM = "Custom period"
MAP, STATION, SKILL, DRIVERS = 0, 1, 2, 3          # tab positions
BACK, FWD = "◀ hour", "hour ▶"
HELD_OUT = "held out: never used to train or tune the model"


# ---------------------------------------------------------------- helpers

def fresh(**state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def featured(i: int) -> core.Period:
    return core.FEATURED[i]


MAY, OCT, SEP17, MAR15, QUIET = (core.FEATURED[i] for i in range(5))


def ok(at: AppTest, allow_errors: int = 0) -> None:
    """No exception and no (unexpected) st.error anywhere on the page."""
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.error) == allow_errors, [e.value for e in at.error]


def set_period(at: AppTest, label: str) -> AppTest:
    return at.selectbox(key="period_label").set_value(label).run()


def set_hour(at: AppTest, t) -> AppTest:
    return at.select_slider(key="hour").set_value(pd.Timestamp(t)).run()


def press(at: AppTest, label: str) -> AppTest:
    btn = [b for b in at.sidebar.button if b.label == label]
    assert len(btn) == 1, f"button {label!r} not found in the sidebar"
    return btn[0].click().run()


def hour_of(at: AppTest) -> pd.Timestamp:
    return pd.Timestamp(at.session_state["hour"])


def set_custom(at: AppTest, start, days: int) -> AppTest:
    at = set_period(at, CUSTOM)
    at.date_input(key="custom_start").set_value(pd.Timestamp(start).date())
    at.number_input(key="custom_days").set_value(days)
    return at.run()


def texts(block) -> list[str]:
    """Every piece of user-facing text in an AppTest block (page, sidebar or tab)."""
    out = []
    for kind in ("title", "header", "subheader", "markdown", "caption", "text", "info",
                 "warning", "error", "success", "code"):
        out += [str(e.value) for e in getattr(block, kind)]
    for m in block.metric:
        out += [str(m.label), str(m.value), str(m.delta)]
    out += cells(block)
    return out


def cells(block) -> list[str]:
    """Cell values of every st.dataframe / st.table in the block, as strings."""
    out = []
    for e in list(block.dataframe) + list(block.table):
        df = e.value
        df = getattr(df, "data", df)                     # a Styler
        df = pd.DataFrame(df)
        out += [str(c) for c in df.columns] + [str(x) for x in df.index]
        out += [str(x) for x in df.to_numpy().ravel()]
    return out


def text_of(block) -> str:
    return "\n".join(texts(block))


def tab_text(at: AppTest, i: int) -> str:
    return text_of(at.tabs[i])


def numbers(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s.replace("−", "-"))]


def has_number(s: str, v: float, tol: float = 0.06) -> bool:
    return any(abs(x - v) <= tol for x in numbers(s))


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
    """Titles, names and other short strings in a figure; no data, no template."""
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
    walk([{k: v for k, v in tr.items()} for tr in fig.get("data", [])])
    return out


def matches(fig: dict, expected: np.ndarray) -> bool:
    exp = np.asarray(expected, dtype=float)
    for y in y_arrays(fig):
        if y.shape == exp.shape and np.array_equal(np.isnan(y), np.isnan(exp)) and \
                np.allclose(y, exp, equal_nan=True, rtol=1e-4, atol=1e-4):
            return True
    return False


def pick(at: AppTest, kind: str, key: str, value) -> AppTest:
    return getattr(at, kind)(key=key).set_value(value).run()


def with_station(period, param, has=True):
    codes = core.stations_with_obs(period, param)
    allc = [s.code for s in core.stations()]
    return codes if has else [c for c in allc if c not in codes]


NAN_WORD = re.compile(r"\bnan\b", re.IGNORECASE)


def assert_no_nan_text(at: AppTest) -> None:
    bad = [t for t in texts(at.main) if NAN_WORD.search(t)]
    assert not bad, bad[:3]
    for e in list(at.dataframe) + list(at.table):
        df = pd.DataFrame(getattr(e.value, "data", e.value))
        assert not df.map(lambda x: isinstance(x, float) and np.isnan(x)).to_numpy().any(), \
            "a table shows a NaN cell instead of a dash"


# ---------------------------------------------------------------- shell and state

@needs_drivers
def test_first_load():                                                       # A1
    at = fresh()
    ok(at)
    assert at.session_state["period_label"] == MAY.label
    assert at.session_state["param"] == "foF2"
    assert hour_of(at) == MAY.start
    assert [t.label for t in at.tabs] == ["Global map", "Station", "Station skill", "Space weather"]
    assert at.select_slider(key="hour").options[0] == style.fmt_hour(MAY.start)
    assert len(at.select_slider(key="hour").options) == 97
    assert at.radio(key="param").value == "foF2"
    assert [s.options for s in at.sidebar.selectbox][0] == \
        [p.label for p in core.available_featured()] + [CUSTOM]
    page = text_of(at.main)
    assert MAY.label in page and style.fmt_hour(MAY.start) in page


@needs_drivers
@pytest.mark.parametrize("period", core.FEATURED, ids=lambda p: p.label.split(" (")[0].split(",")[0])
def test_each_featured_period(period):                                       # A2
    if period not in core.available_featured():
        pytest.skip("period outside the driver file")
    at = set_period(fresh(), period.label)
    ok(at)
    assert hour_of(at) == period.start
    assert len(at.select_slider(key="hour").options) == period.hours.size
    assert len(at.tabs) == 4
    for i in range(4):                                   # every view drew something
        assert texts(at.tabs[i]) or at.tabs[i].get("plotly_chart")
        assert "being built" not in tab_text(at, i)


@needs_drivers
@pytest.mark.parametrize("days", [1, 7])
def test_custom_period_valid(days):                                          # A3
    at = set_custom(fresh(), "2024-05-10", days)
    ok(at)
    assert at.session_state["period_label"] == CUSTOM
    assert len(at.select_slider(key="hour").options) == 24 * days
    assert hour_of(at) == pd.Timestamp("2024-05-10")
    assert len(at.tabs) == 4
    assert f"{24 * days} hours" in text_of(at.main)


@needs_drivers
def test_custom_period_at_range_edges():                                     # A3
    first, last = core.driver_range()
    candidates = [first.normalize() if first == first.normalize() else None,
                  (last.normalize() - pd.Timedelta(days=6)) if last.hour == 23 else None]
    ran = 0
    for start, days in zip(candidates, (1, 7)):
        if start is None:
            continue
        try:
            core.check_period(start, days)
        except ValueError:
            continue
        at = set_custom(fresh(), start, days)
        ok(at)
        assert len(at.select_slider(key="hour").options) == 24 * days
        ran += 1
    if not ran:
        pytest.skip("no day-aligned edge in this driver file")


@needs_drivers
def test_custom_period_invalid_end_past_range():                             # A4
    first, last = core.driver_range()
    at = set_custom(fresh(), last.date(), 7)
    with pytest.raises(ValueError) as exc:
        core.check_period(pd.Timestamp(last.date()), 7)
    assert not at.exception
    assert len(at.error) == 1
    assert at.error[0].value == str(exc.value)
    assert len(at.tabs) == 0                              # no views drawn
    assert not at.get("plotly_chart")


@needs_drivers
def test_custom_period_invalid_recovers():                                   # A4
    # the date input itself stops a start before the first predictable day;
    # a valid start whose end passes the last hour is what reaches the error
    _, last = core.driver_range()
    at = set_custom(fresh(), last.date(), 3)
    assert len(at.error) == 1 and len(at.tabs) == 0
    at.date_input(key="custom_start").set_value(dt.date(2024, 5, 10)).run()
    ok(at)
    assert len(at.tabs) == 4


@needs_drivers
def test_switch_period_keeps_hour_inside():                                  # A5
    at = set_hour(fresh(), "2024-05-11 12:00")
    at = set_period(at, CUSTOM)                           # default custom: 2024-05-10, 3 days
    ok(at)
    assert hour_of(at) == pd.Timestamp("2024-05-11 12:00")
    assert style.fmt_hour(hour_of(at)) in text_of(at.main)
    # and back: the hour is inside the May storm too
    at = set_period(at, MAY.label)
    ok(at)
    assert hour_of(at) == pd.Timestamp("2024-05-11 12:00")


@needs_drivers
@pytest.mark.parametrize("target", [OCT, SEP17, MAR15, QUIET],
                         ids=["oct2024", "sep2017", "mar2015", "quiet2019"])
def test_switch_period_moves_hour_outside(target):                           # A6
    if target not in core.available_featured():
        pytest.skip("period outside the driver file")
    at = set_hour(fresh(), "2024-05-12 06:00")
    at = set_period(at, target.label)
    ok(at)
    assert hour_of(at) == target.start
    assert style.fmt_hour(target.start) in text_of(at.main)


@needs_drivers
def test_hour_buttons_stop_at_the_ends():                                    # A7
    at = fresh()
    assert [b.disabled for b in at.sidebar.button if b.label == BACK] == [True]
    at = press(at, BACK)
    ok(at)
    assert hour_of(at) == MAY.start
    at = set_hour(at, MAY.end)
    ok(at)
    assert [b.disabled for b in at.sidebar.button if b.label == FWD] == [True]
    at = press(at, FWD)
    ok(at)
    assert hour_of(at) == MAY.end
    at = press(at, BACK)                                  # and it still moves the other way
    assert hour_of(at) == MAY.end - pd.Timedelta(hours=1)
    ok(at)


@needs_drivers
def test_forward_then_back_returns():                                        # A8
    at = set_hour(fresh(), "2024-05-11 06:00")
    at = press(at, FWD)
    ok(at)
    assert hour_of(at) == pd.Timestamp("2024-05-11 07:00")
    assert style.fmt_hour(hour_of(at)) in text_of(at.main)
    at = press(at, BACK)
    ok(at)
    assert hour_of(at) == pd.Timestamp("2024-05-11 06:00")
    assert style.fmt_hour(hour_of(at)) in text_of(at.main)


@needs_drivers
def test_forward_from_start_moves_one_hour():                                # A8
    at = press(fresh(), FWD)
    ok(at)
    assert hour_of(at) == MAY.start + pd.Timedelta(hours=1)


@needs_drivers
def test_switch_parameter_every_view_follows():                              # A9
    at = set_hour(set_period(fresh(), SEP17.label), SEP17.start + pd.Timedelta(hours=30))
    hour = hour_of(at)
    for i in (MAP, STATION):                              # foF2: MHz, no km on the figures
        s = " ".join(fig_strings(charts(at.tabs[i])[0])).replace("IGRF, 300 km", "")   # legend name of the equator
        assert re.search(r"\bMHz\b", s) and not re.search(r"\bkm\b", s), (i, s[:300])
    at = pick(at, "radio", "param", "hmF2")
    ok(at)
    assert at.session_state["param"] == "hmF2"
    assert hour_of(at) == hour
    assert at.session_state["period_label"] == SEP17.label
    for i in (MAP, STATION):
        figs = charts(at.tabs[i])
        assert figs, f"tab {i} shows no figure"
        s = " ".join(fig_strings(figs[0]))
        assert re.search(r"\bkm\b", s) and not re.search(r"\bMHz\b", s), (i, s[:300])
    assert "hmF2" in tab_text(at, MAP) or "hmF2" in " ".join(fig_strings(charts(at.tabs[MAP])[0]))
    at = pick(at, "radio", "param", "foF2")
    ok(at)
    assert hour_of(at) == hour


@needs_drivers
@pytest.mark.parametrize("period, held_out, word", [
    (MAY, True, "test"), (OCT, True, "test"),
    (SEP17, False, "validation"), (MAR15, False, "train"), (QUIET, False, "train")],
    ids=["may2024", "oct2024", "sep2017", "mar2015", "quiet2019"])
def test_split_badge(period, held_out, word):                                # A10
    if period not in core.available_featured():
        pytest.skip("period outside the driver file")
    at = set_period(fresh(), period.label)
    ok(at)
    assert core.split_of(period) == [word]
    page = text_of(at.main)
    assert page.count(HELD_OUT) == (1 if held_out else 0)
    notes = [e.value.lower() for e in list(at.warning) + list(at.info)]
    assert any(word in n for n in notes), notes
    others = {"test", "validation", "train"} - {word}
    if word != "train":
        assert not any(o in n for n in notes for o in others if o != "train"), notes
    # the badge sits once, above the tabs: not in any tab
    for i in range(4):
        assert HELD_OUT not in tab_text(at, i)


@needs_drivers
def test_split_badge_custom_period_across_year_boundary():                   # A10
    # 2016-12-31 .. 2017-01-02 is train + validation (C12); both notes show
    at = set_custom(fresh(), "2016-12-31", 3)
    ok(at)
    notes = " ".join(e.value.lower() for e in list(at.warning) + list(at.info))
    assert "train" in notes and "validation" in notes
    assert HELD_OUT not in text_of(at.main)


@needs_drivers
def test_ten_rapid_changes_end_in_the_last_state():                          # A11
    at = fresh()
    hours = MAY.hours
    expect = 0
    moves = [("slider", 40), ("fwd",), ("fwd",), ("back",), ("slider", 10), ("back",),
             ("fwd",), ("fwd",), ("slider", 96), ("back",)]
    assert len(moves) == 10
    for m in moves:
        if m[0] == "slider":
            at = set_hour(at, hours[m[1]])
            expect = m[1]
        elif m[0] == "fwd":
            at = press(at, FWD)
            expect = min(expect + 1, 96)
        else:
            at = press(at, BACK)
            expect = max(expect - 1, 0)
        ok(at)
        assert hour_of(at) == hours[expect]
    assert expect == 95
    assert style.fmt_hour(hours[95]) in text_of(at.main)
    assert at.select_slider(key="hour").value == hours[95]


# ---------------------------------------------------------------- map

@needs_drivers
def test_map_defaults_and_layers():                                          # M (shell)
    at = fresh()
    ok(at)
    assert at.radio(key="map_layer").value == "difference"
    assert at.checkbox(key="map_stations").value is True
    assert list(at.radio(key="map_layer").options) == list(style.LAYERS.values())
    assert len(charts(at.tabs[MAP])) == 2             # the map and the cell chart
    for kind in ("pyiri", "corrected", "difference", "spread"):
        at = pick(at, "radio", "map_layer", kind)
        ok(at)
        assert len(charts(at.tabs[MAP])) == 2


@needs_drivers
def test_map_header_line_hour_kp_dst():                                      # M (above the map)
    at = set_hour(fresh(), "2024-05-11 00:00")
    s = core.hour_summary(hour_of(at))
    text = tab_text(at, MAP)
    assert style.fmt_hour(hour_of(at)) in text
    assert "Kp" in text and "Dst" in text and "nT" in text
    assert has_number(text, s["kp"]) and has_number(text, s["dst"])


@needs_drivers
def test_hmf2_fallback_note_on_a_fallback_hour():                            # M7
    hour = MAY.start + pd.Timedelta(hours=5)
    s = core.hour_summary(hour)
    assert not s["hmf2_corrected"]
    at = set_hour(pick(fresh(), "radio", "param", "hmF2"), hour)
    ok(at)
    note = (f"hmF2 not corrected this hour: 81-day F10.7 is {s['f107_81']:.1f} sfu, "
            f"above the model's limit of {core.HMF2_LIMIT:.0f} sfu")
    for i in (MAP, STATION):
        assert note in tab_text(at, i), (i, tab_text(at, i)[:500])


@needs_drivers
def test_hmf2_no_note_when_corrected():                                      # M7
    hour = QUIET.start + pd.Timedelta(hours=12)
    assert core.hour_summary(hour)["hmf2_corrected"]
    at = set_hour(pick(set_period(fresh(), QUIET.label), "radio", "param", "hmF2"), hour)
    ok(at)
    assert "hmF2 not corrected" not in text_of(at.main)


@needs_drivers
def test_all_nan_hour_shows_reason_not_empty_map():                          # M8
    at = set_custom(fresh(), "2011-01-01", 1)
    ok(at)
    at = pick(at, "radio", "map_layer", "pyiri")
    ok(at)
    infos = [e.value for e in at.tabs[MAP].info]
    hit = [v for v in infos if v.startswith("No values for this hour")]
    assert hit, infos
    assert len(hit[0]) > len("No values for this hour:") + 10       # says why
    # no map, but the cell chart is still drawn (spec: cell section drawn without values)
    assert len(charts(at.tabs[MAP])) == 1
    assert not any(t.get("type") == "heatmap" for f in charts(at.tabs[MAP]) for t in f["data"])
    for kind in ("corrected", "difference"):
        at = pick(at, "radio", "map_layer", kind)
        ok(at)
        assert any(e.value.startswith("No values for this hour") for e in at.tabs[MAP].info)
    # the other views still render for that day
    assert "being built" not in tab_text(at, STATION)


@needs_drivers
def test_foF2_below_zero_caption():                                          # M12
    grid = core.global_grid(MAY)
    v = grid.values["foF2"]["corrected"]
    neg = (v < 0).sum(axis=(1, 2))
    assert neg.max() > 0
    bad, good = int(neg.argmax()), int(np.argmin(neg))
    assert neg[good] == 0
    at = pick(fresh(), "radio", "map_layer", "corrected")
    at = set_hour(at, grid.hours[bad])
    ok(at)
    text = tab_text(at, MAP)
    m = re.search(r"(\d[\d,]*) cells show foF2 below 0 MHz", text)
    assert m, text
    assert int(m.group(1).replace(",", "")) == int(neg[bad])
    assert "not physical" in text
    i, j = np.unravel_index(np.nanargmin(v[bad]), v[bad].shape)
    lowest = float(v[bad][i, j])
    assert has_number(text.split("below 0 MHz", 1)[1], lowest, tol=0.011)
    assert style.fmt_place(float(grid.lat[i]), float(grid.lon[j])) in text
    # not clipped: the heatmap still holds the negative values
    figs = charts(at.tabs[MAP])
    assert figs
    zs = [np.asarray(_decode(t.get("z")), dtype=float) for t in figs[0]["data"]
          if t.get("type") == "heatmap" and t.get("z") is not None]
    if zs and zs[0].ndim == 2:
        assert np.nanmin(zs[0]) < 0
    # an hour without negatives: no caption
    at = set_hour(at, grid.hours[good])
    ok(at)
    assert "below 0 MHz" not in tab_text(at, MAP)


@needs_drivers
def test_foF2_below_zero_caption_not_on_other_layers():                      # M12
    grid = core.global_grid(MAY)
    bad = int(((grid.values["foF2"]["corrected"] < 0).sum(axis=(1, 2))).argmax())
    at = set_hour(fresh(), grid.hours[bad])
    for kind in ("pyiri", "difference"):
        at = pick(at, "radio", "map_layer", kind)
        ok(at)
        assert "below 0 MHz" not in tab_text(at, MAP)
    at = pick(at, "radio", "map_layer", "corrected")
    at = pick(at, "radio", "param", "hmF2")
    ok(at)
    assert "below 0 MHz" not in tab_text(at, MAP)


@needs_drivers
@pytest.mark.parametrize("param, unit, period", [("foF2", "MHz", MAY), ("hmF2", "km", QUIET)])
def test_map_summary_sentence(param, unit, period):                          # M9 (user-visible)
    k = 30
    grid = core.global_grid(period)
    d = grid.values[param]["difference"][k]
    at = set_period(fresh(), period.label)
    at = set_hour(pick(at, "radio", "param", param), period.start + pd.Timedelta(hours=k))
    ok(at)
    text = tab_text(at, MAP).replace("\u2212", "-")
    m = re.search(r"Area-weighted mean change (-?\d+\.\d+) (\S+); largest (-?\d+\.\d+) (\S+) at",
                  text)
    assert m, text
    assert m.group(2) == unit and m.group(4).rstrip(".") == unit
    w = np.broadcast_to(np.cos(np.radians(grid.lat))[:, None], d.shape)
    fin = np.isfinite(d)
    wmean = float((d[fin] * w[fin]).sum() / w[fin].sum())
    tol = 0.5 * 10 ** -style.DECIMALS[param] + 1e-6          # the text is rounded
    assert float(m.group(1)) == pytest.approx(wmean, abs=tol)
    idx = np.nanargmax(np.abs(d))
    assert float(m.group(3)) == pytest.approx(float(d.ravel()[idx]), abs=tol)
    i, j = np.unravel_index(idx, d.shape)
    assert style.fmt_place(float(grid.lat[i]), float(grid.lon[j])) in text


@needs_drivers
def test_map_summary_no_change_on_hmf2_fallback():                           # M9
    at = set_hour(pick(fresh(), "radio", "param", "hmF2"), MAY.start + pd.Timedelta(hours=30))
    ok(at)
    text = tab_text(at, MAP)
    assert "No change this hour: the corrected hmF2 equals PyIRI's." in text
    assert "mean change" not in text.lower()


@needs_drivers
def test_missing_input_note_not_limit_wording():                              # M13, S11
    at = fresh(period_label=CUSTOM, custom_start=dt.date(2011, 1, 2), custom_days=1)
    at = pick(at, "radio", "param", "hmF2")
    at = pick(at, "radio", "map_layer", "pyiri")
    at = set_hour(at, "2011-01-02 05:00")
    ok(at)
    note = "hmF2 not corrected this hour: an input is missing."
    for i in (MAP, STATION, DRIVERS):
        t = tab_text(at, i)
        assert note in t, (i, t[:400])
        assert "above the model's limit" not in t, i


@needs_drivers
def test_limit_note_on_station_tab_in_may_2024():                            # S11
    at = pick(fresh(), "radio", "param", "hmF2")
    ok(at)
    t = tab_text(at, STATION)
    assert "above the model's limit of 157 sfu" in t
    assert "an input is missing" not in t


# ---------------------------------------------------------------- station

@needs_labels
@pytest.mark.parametrize("period", [MAY, SEP17, MAR15], ids=["may2024", "sep2017", "mar2015"])
@pytest.mark.parametrize("param", ["foF2", "hmF2"])
def test_station_default_is_first_with_observations(period, param):        # S1
    if period not in core.available_featured():
        pytest.skip("period outside the driver file")
    # a first load straight into the period: the default is computed for it
    at = fresh(period_label=period.label, param=param)
    ok(at)
    assert at.session_state["station_code"] == core.stations_with_obs(period, param)[0]
    assert at.selectbox(key="station_code").value is not None


@needs_labels
def test_station_default_without_any_observations():                         # S1
    p = core.check_period("2000-01-01", 1)
    assert not core.stations_with_obs(p, "foF2")
    at = fresh(period_label=CUSTOM, custom_start=dt.date(2000, 1, 1), custom_days=1)
    ok(at)
    assert at.session_state["station_code"] == core.stations()[0].code
    first = core.stations()[0]
    assert f"{first.code} has no foF2 observations in this period." in tab_text(at, STATION)


@needs_labels
def test_station_select_label_and_model_radio():                             # S (shell)
    at = fresh()
    code = at.session_state["station_code"]
    st_ = core.station(code)
    expect = f"{code}  {style.fmt_place(st_.lat, st_.lon)}"
    assert expect in list(at.selectbox(key="station_code").options)
    assert len(at.selectbox(key="station_code").options) == 103
    assert at.radio(key="station_model").value == "seen"
    labels = list(at.radio(key="station_model").options)
    assert labels == ["Released model", "Model that never saw this station"]


@needs_labels
def test_station_selection_survives_period_change():                         # S (state)
    code = core.stations_with_obs(MAY, "foF2")[3]
    at = pick(fresh(), "selectbox", "station_code", code)
    ok(at)
    assert at.session_state["station_code"] == code
    at = set_period(at, SEP17.label)
    ok(at)
    assert at.session_state["station_code"] in [s.code for s in core.stations()]
    at = pick(at, "radio", "param", "hmF2")
    ok(at)
    assert not at.tabs[STATION].error


@needs_labels
def test_unseen_model_caption_and_values():                                  # S5
    code = core.stations_with_obs(MAY, "foF2")[0]
    seen = core.station_series(code, MAY, "seen")
    unseen = core.station_series(code, MAY, "unseen")
    assert not np.allclose(seen["foF2"], unseen["foF2"], equal_nan=True)
    at = fresh()
    assert any(matches(f, seen["foF2"].to_numpy()) for f in charts(at.tabs[STATION]))
    at = pick(at, "radio", "station_model", "unseen")
    ok(at)
    assert at.session_state["station_model"] == "unseen"
    caps = [c.value for c in at.tabs[STATION].caption]
    assert any("station" in c.lower() and len(c) > 20 for c in caps), caps
    figs = charts(at.tabs[STATION])
    assert figs
    assert any(matches(f, unseen["foF2"].to_numpy()) for f in figs)
    assert not any(matches(f, seen["foF2"].to_numpy()) for f in figs)
    assert any(matches(f, unseen["foF2_pyiri"].to_numpy()) for f in figs)   # PyIRI line unchanged
    assert hour_of(at) == MAY.start


@needs_labels
def test_station_without_observations_info_and_model_lines():                # S6
    code = with_station(OCT, "foF2", has=False)[0]
    at = set_period(fresh(), OCT.label)
    at = pick(at, "selectbox", "station_code", code)
    ok(at)
    assert f"{code} has no foF2 observations in this period." in \
        [e.value for e in at.tabs[STATION].info]
    figs = charts(at.tabs[STATION])
    assert figs, "chart missing for a station without observations"
    df = core.station_series(code, OCT, "seen")
    assert any(matches(f, df["foF2_pyiri"].to_numpy()) for f in figs)
    assert any(matches(f, df["foF2"].to_numpy()) for f in figs)
    # and the message goes away for a station that has observations
    at = pick(at, "selectbox", "station_code", core.stations_with_obs(OCT, "foF2")[0])
    ok(at)
    assert not [e for e in at.tabs[STATION].info if "has no" in e.value]


@needs_labels
def test_station_with_foF2_but_no_hmF2():                                    # S10
    only = [c for c in core.stations_with_obs(MAY, "foF2")
            if c not in core.stations_with_obs(MAY, "hmF2")]
    assert only, "no foF2-only station in May 2024"
    code = only[0]
    at = pick(fresh(), "selectbox", "station_code", code)
    ok(at)
    assert not [e for e in at.tabs[STATION].info if "has no" in e.value]
    at = pick(at, "radio", "param", "hmF2")
    ok(at)
    assert f"{code} has no hmF2 observations in this period." in \
        [e.value for e in at.tabs[STATION].info]
    assert charts(at.tabs[STATION])
    # the hmF2 note still shows on a fallback hour, in words
    assert "hmF2 not corrected this hour" in tab_text(at, STATION)


@needs_labels
def test_station_scores_table_is_shown():                                    # S (user-visible)
    at = fresh()
    ok(at)
    assert at.tabs[STATION].dataframe or at.tabs[STATION].table or "RMSE" in tab_text(at, STATION)
    assert "RMSE" in tab_text(at, STATION)
    assert "%" in tab_text(at, STATION)


# ---------------------------------------------------------------- space weather

@needs_drivers
@pytest.mark.parametrize("period, offset", [(MAY, 0), (MAY, 24), (MAY, 60), (QUIET, 12),
                                            (MAR15, 40)])
def test_values_table_matches_hour_summary(period, offset):                  # D6
    if period not in core.available_featured():
        pytest.skip("period outside the driver file")
    at = set_period(fresh(), period.label)
    at = set_hour(at, period.start + pd.Timedelta(hours=offset))
    ok(at)
    s = core.hour_summary(hour_of(at))
    text = tab_text(at, DRIVERS)
    for k in ("kp", "dst", "ae", "f107", "f107_81"):
        assert has_number(text, s[k]), (k, s[k], text[-600:])
    for label in ("Kp", "Dst", "AE", "F10.7"):
        assert label in text
    assert "nT" in text and "sfu" in text
    figs = charts(at.tabs[DRIVERS])
    assert len(figs) == 1                                  # the four panels are one figure


@needs_drivers
def test_values_table_follows_the_hour_buttons():                            # D6
    at = set_hour(fresh(), "2024-05-11 00:00")
    before = core.hour_summary(hour_of(at))
    at = press(at, FWD)
    ok(at)
    after = core.hour_summary(hour_of(at))
    assert before != after
    text = tab_text(at, DRIVERS)
    assert has_number(text, after["dst"]) and has_number(text, after["ae"])


# ---------------------------------------------------------------- cross-cutting

@needs_drivers
def test_tab_order_and_no_placeholders():                                    # spec: three tabs
    at = fresh()
    assert [t.label for t in at.tabs] == ["Global map", "Station", "Station skill", "Space weather"]
    for i in range(4):
        assert "being built" not in tab_text(at, i)


@needs_drivers
def test_units_are_in_the_text():                                            # spec: units
    at = fresh()
    page = text_of(at.main)
    assert style.fmt_hour(MAY.start) in page and " UT" in page
    for i in (MAP, STATION, DRIVERS):
        fig = charts(at.tabs[i])[0]
        s = " ".join(fig_strings(fig))
        if i == DRIVERS:
            for u in ("sfu", "nT"):
                assert u in s
        else:
            assert re.search(r"\bMHz\b", s)
    at = pick(at, "radio", "param", "hmF2")
    assert "hmF2" in " ".join(fig_strings(charts(at.tabs[STATION])[0]))


@needs_labels
@pytest.mark.parametrize("param", ["foF2", "hmF2"])
@pytest.mark.parametrize("period", [MAY, QUIET], ids=["may2024", "quiet2019"])
def test_no_literal_nan_anywhere(period, param):                             # E4 (automated part)
    at = pick(set_period(fresh(), period.label), "radio", "param", param)
    ok(at)
    assert_no_nan_text(at)
    for kind in ("pyiri", "corrected", "difference"):
        at = pick(at, "radio", "map_layer", kind)
        ok(at)
        assert_no_nan_text(at)
    at = pick(at, "radio", "station_model", "unseen")
    ok(at)
    assert_no_nan_text(at)


@needs_labels
def test_no_literal_nan_for_station_without_data_and_missing_day():          # E4 / S6 / M8
    code = with_station(OCT, "foF2", has=False)[0]
    at = pick(set_period(fresh(), OCT.label), "selectbox", "station_code", code)
    ok(at)
    assert_no_nan_text(at)
    at = set_custom(fresh(), "2011-01-01", 1)
    ok(at)
    assert_no_nan_text(at)


@needs_labels
def test_every_control_once_in_every_state_raises_nothing():                 # E1 (automated part)
    at = fresh()
    for period in core.available_featured():
        at = set_period(at, period.label)
        for param in ("foF2", "hmF2"):
            at = pick(at, "radio", "param", param)
            at = set_hour(at, period.start + pd.Timedelta(hours=len(period.hours) // 2))
            ok(at)
    at = pick(at, "checkbox", "map_stations", False)
    ok(at)
    at = pick(at, "checkbox", "map_stations", True)
    ok(at)
