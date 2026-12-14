"""Space weather view: figure builders. Matrix rows D1 to D7 in docs/app-test-matrix.md."""
import os

import numpy as np
import pandas as pd
import pytest

from iricoeff.app import core, style, view_drivers as vd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
needs_drivers = pytest.mark.skipif(
    not os.path.exists(os.path.join(ROOT, "data", "drivers.parquet")),
    reason="data/drivers.parquet not present")

STORM, QUIET = None, None


def _fig(period, hour=None):
    ds = core.driver_series(period, pad_hours=24)
    hour = period.start + pd.Timedelta(hours=30) if hour is None else hour
    return ds, vd.drivers_figure(ds, period, hour)


def _trace(fig, name):
    return next(t for t in fig.data if t.name == name)


def _ts(v):
    return pd.Timestamp(v)


@needs_drivers
def test_four_panels_in_order_with_units():                  # D1
    ds, fig = _fig(core.FEATURED[0])
    titles = [fig.layout[f"yaxis{'' if i == 1 else i}"].title.text for i in range(1, 5)]
    assert titles == ["F10.7 (sfu)", "Kp", "Dst (nT)", "AE (nT)"]
    assert titles == [style.axis_title(p) for p in ("f107", "kp", "dst", "ae")]
    # shared x: every lower axis matches the first
    # (plotly links the upper axes to the bottom one, which carries the tick labels)
    assert [fig.layout[f"xaxis{i}"].matches for i in (1, 2, 3)] == ["x4"] * 3
    # panels stacked top to bottom in the same order
    doms = [fig.layout[f"yaxis{'' if i == 1 else i}"].domain for i in range(1, 5)]
    assert all(doms[i][0] > doms[i + 1][1] for i in range(3))
    assert _trace(fig, "Dst").yaxis == "y3" and _trace(fig, "AE").yaxis == "y4"
    assert _trace(fig, "F10.7, daily value used").line.shape == "hv"


@needs_drivers
@pytest.mark.parametrize("i", [0, 4])
def test_span_is_period_plus_24h(i):                         # D2
    p = core.FEATURED[i]
    ds, fig = _fig(p)
    assert ds.index[0] == p.start - pd.Timedelta(hours=24) and ds.index[-1] == p.end
    lo, hi = fig.layout.xaxis.range
    assert _ts(lo) <= p.start - pd.Timedelta(hours=24) and _ts(hi) >= p.end
    t = _trace(fig, "AE")
    assert _ts(t.x[0]) == p.start - pd.Timedelta(hours=24) and _ts(t.x[-1]) == p.end


@needs_drivers
def test_hmf2_limit_line():                                  # D3
    _, fig = _fig(core.FEATURED[0])
    t = _trace(fig, "hmF2 correction limit (81-day mean)")
    assert list(t.y) == [core.HMF2_LIMIT] * 2 == [157.0] * 2
    assert t.line.dash == "dot" and t.yaxis == "y"
    assert _ts(t.x[0]) <= core.FEATURED[0].start - pd.Timedelta(hours=24)


@needs_drivers
@pytest.mark.parametrize("i", [0, 4])
def test_kp_bars_one_per_block_three_levels(i):              # D4
    p = core.FEATURED[i]
    ds, fig = _fig(p)
    bars = [t for t in fig.data if t.type == "bar"]
    assert len(bars) == 3
    n = sum(len(t.x) for t in bars)
    span = pd.date_range(ds.index[0].floor("3h"), ds.index[-1], freq="3h")
    assert n == len(span) == (len(p.hours) + 24 + 2) // 3    # 3-hour blocks in the span
    for t, (_, colour), lvl in zip(bars, style.KP_LEVELS, range(3)):
        assert t.marker.color == colour
        for x, y in zip(t.x, t.y):
            assert _ts(x).hour % 3 == 0
            assert vd.kp_level(y) == lvl
            assert (y < 5) if lvl == 0 else (5 <= y < 7) if lvl == 1 else y >= 7
            # the bar's value is what the hourly column holds in that block
            assert ds.kp[_ts(x)] == pytest.approx(y)
    storm = _trace(fig, "storm (Kp 5)")
    assert list(storm.y) == [5, 5] and storm.line.dash == "dot" and storm.yaxis == "y2"


@needs_drivers
def test_kp_levels_follow_the_data():                        # D4
    _, storm = _fig(core.FEATURED[0])
    _, quiet = _fig(core.FEATURED[4])
    storm_hi = [t for t in storm.data if t.type == "bar"][2]
    assert len(storm_hi.x) > 0 and max(storm_hi.y) >= 8.5      # Kp 9 storm
    quiet_bars = [t for t in quiet.data if t.type == "bar"]
    assert len(quiet_bars[1].x) == 0 and len(quiet_bars[2].x) == 0
    assert len(quiet_bars[0].x) > 0


def test_kp_blocks_synthetic():                              # D4
    idx = pd.date_range("2024-01-01", periods=9, freq="h")
    ds = pd.DataFrame({"kp": [1, 1, 1, 5, 5, 5, 7.3, 7.3, 7.3]}, index=idx)
    b = vd.kp_blocks(ds)
    assert list(b.index.hour) == [0, 3, 6]
    assert list(b.level) == [0, 1, 2] and list(b.kp) == [1, 5, 7.3]


@needs_drivers
def test_markers_on_every_panel():                           # D5
    p = core.FEATURED[0]
    hour = p.start + pd.Timedelta(hours=40)
    _, fig = _fig(p, hour)
    for name, when in (("selected hour", hour), ("period start", p.start)):
        s = [s for s in fig.layout.shapes if s.name == name]
        assert len(s) == 4
        assert sorted(x.xref for x in s) == ["x", "x2", "x3", "x4"]
        assert sorted(x.yref for x in s) == [f"y{k} domain".replace("y1", "y") for k in
                                              ("1", "2", "3", "4")]
        assert all(_ts(x.x0) == when == _ts(x.x1) and (x.y0, x.y1) == (0, 1) for x in s)
    lead = [s for s in fig.layout.shapes if s.name == "lead-in"]
    assert len(lead) == 4
    assert all(_ts(s.x0) == p.start - pd.Timedelta(hours=24) and _ts(s.x1) == p.start
               for s in lead)
    assert any(a.text == "previous day (model input)" for a in fig.layout.annotations)


@needs_drivers
def test_values_table_equals_hour_summary():                 # D6
    p = core.FEATURED[0]
    for hour in (p.start, p.start + pd.Timedelta(hours=33)):
        s = core.hour_summary(hour)
        t = vd.summary_table(s).set_index("Index").Value
        assert t["Kp"] == f"{s['kp']:.1f}"
        assert t["Dst"] == f"{s['dst']:.0f} nT".replace("-", "\u2212")
        assert t["AE"] == f"{s['ae']:.0f} nT".replace("-", "\u2212")
        assert t["F10.7 (daily, used by the model)"] == f"{s['f107']:.1f} sfu"
        assert t["F10.7, 81-day mean"] == f"{s['f107_81']:.1f} sfu"
        assert t["hmF2 corrected"] == ("yes" if s["hmf2_corrected"] else "no")
    # May 2024: 81-day mean is above 157, so hmF2 is not corrected, said in words
    s = core.hour_summary(p.start)
    assert s["hmf2_corrected"] is False
    assert "above the model's limit of 157 sfu" in vd.fallback_note(s)


def test_table_nan_is_dash():                                # D6
    s = dict(kp=np.nan, dst=np.nan, ae=np.nan, f107=np.nan, f107_81=np.nan,
             hmf2_corrected=False)
    t = vd.summary_table(s)
    assert "nan" not in " ".join(t.Value).lower()
    assert list(t.Value[:5]) == ["—"] * 5


def test_missing_values_are_gaps():                          # D7
    idx = pd.date_range("2024-05-09", "2024-05-12 23:00", freq="h")
    n = len(idx)
    ds = pd.DataFrame({"f107": 150.0, "f107_81": 140.0, "kp": 2.0, "dst": -10.0, "ae": 100.0},
                      index=idx)
    ds.iloc[30:40] = np.nan
    p = core.Period(pd.Timestamp("2024-05-10"), idx[-1], "synthetic")
    fig = vd.drivers_figure(ds, p, pd.Timestamp("2024-05-11 00:00"))
    for name in ("F10.7, daily value used", "F10.7, 81-day mean", "Dst", "AE"):
        t = _trace(fig, name)
        y = np.asarray(t.y, dtype=float)
        assert t.connectgaps is False
        assert np.isnan(y[30:40]).all() and not (y == 0).any() and len(y) == n
    # Kp blocks fully missing are left out, not drawn as zero
    bars = [t for t in fig.data if t.type == "bar"]
    assert sum(len(t.x) for t in bars) == n // 3 - 3          # blocks 12..13 (hours 36..38) and edges
    assert all(v > 0 for t in bars for v in t.y)


@needs_drivers
def test_tab_renders_in_app():                               # smoke (D6, D + A)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "src", "iricoeff", "app", "main.py"),
                           default_timeout=120).run()
    assert not at.exception


@needs_drivers
def test_legend_outside_every_panel():                       # D1
    _, fig = _fig(core.FEATURED[0])
    lg = fig.layout.legend
    assert lg.yanchor == "top" and lg.y < 0
    lows = [fig.layout[f"yaxis{'' if i == 1 else i}"].domain[0] for i in range(1, 5)]
    assert lg.y < min(lows)
    assert fig.layout.margin.b >= 100


@needs_drivers
def test_table_uses_real_minus():                            # D6
    s = core.hour_summary(pd.Timestamp("2024-05-11 06:00"))
    assert s["dst"] < 0
    t = vd.summary_table(s).set_index("Index").Value
    assert t["Dst"] == f"\u2212{abs(s['dst']):.0f} nT"
    assert "-" not in t["Dst"]
