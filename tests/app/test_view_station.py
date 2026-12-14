"""Station tab builders (matrix rows S1 to S10 in docs/app-test-matrix.md)."""
import os

import numpy as np
import pandas as pd
import pytest

from iricoeff.app import core, style, view_station as vs

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAVE = (os.path.exists(os.path.join(ROOT, "data", "drivers.parquet"))
        and os.path.isdir(os.path.join(ROOT, "data", "labels")))
needs_data = pytest.mark.skipif(not HAVE, reason="data/labels or data/drivers.parquet not present")

STORM, QUIET = core.FEATURED[0], core.FEATURED[4]


@pytest.fixture(scope="module")
def storm_station():
    code = core.stations_with_obs(STORM, "hmF2")[0]
    return code, core.station_series(code, STORM)


def _f81(period):
    return core.driver_series(period)["f107_81"].to_numpy()


def _trace(fig, name):
    return next(t for t in fig.data if t.name == name)


@needs_data
def test_default_station():  # S1
    codes = [s.code for s in core.stations()]
    with_obs = core.stations_with_obs(STORM, "foF2")
    assert vs.default_station(with_obs, codes) == with_obs[0]
    assert vs.default_station([], codes) == codes[0]


@needs_data
def test_three_traces(storm_station):  # S2
    code, df = storm_station
    fig = vs.series_figure(df, "foF2", STORM.hours[10])
    obs, py, cor = _trace(fig, "Observed"), _trace(fig, "PyIRI"), _trace(fig, "Corrected")
    assert obs.mode == "markers" and obs.marker.color == style.OBSERVED
    assert py.mode == "lines" and py.line.color == style.PYIRI
    assert py.line.width == 4 and cor.line.width == 2 and py.line.width > cor.line.width
    assert [t.name for t in fig.data[:3]] == ["Observed", "PyIRI", "Corrected"]
    assert cor.mode == "lines" and cor.line.color == style.CORRECTED
    assert fig.layout.yaxis.title.text == "foF2 (MHz)"
    assert "UT" in fig.layout.xaxis.title.text
    assert fig.layout.paper_bgcolor is None and fig.layout.plot_bgcolor is None
    fig = vs.series_figure(df, "foF2", STORM.hours[10], "unseen")
    assert _trace(fig, "Corrected (never saw this station)")


@needs_data
def test_gaps_preserved(storm_station):  # S3
    code, df = storm_station
    df = df.copy()
    df.loc[3, ["hmF2_obs", "hmF2_pyiri", "hmF2"]] = np.nan
    fig = vs.series_figure(df, "hmF2", STORM.hours[0])
    for t in fig.data[:3]:
        assert t.connectgaps is False
    for t, col in zip(fig.data[:3], ["hmF2_obs", "hmF2_pyiri", "hmF2"]):
        y = np.asarray(t.y, dtype=float)
        assert np.isnan(y[3])
        np.testing.assert_array_equal(np.isnan(y), df[col].isna().to_numpy())
        assert not (y == 0).any()


@needs_data
def test_hour_marker(storm_station):  # S4
    _, df = storm_station
    h = STORM.hours[20]
    fig = vs.series_figure(df, "foF2", h)
    lines = [s for s in fig.layout.shapes if s.type == "line"]
    assert len(lines) == 1
    assert pd.Timestamp(lines[0].x0) == h and pd.Timestamp(lines[0].x1) == h


@needs_data
def test_unseen_model_values():  # S5
    code = core.stations_with_obs(QUIET, "foF2")[0]
    seen = core.station_series(code, QUIET, "seen")
    unseen = core.station_series(code, QUIET, "unseen")
    fig = vs.series_figure(unseen, "foF2", QUIET.hours[0], "unseen")
    np.testing.assert_allclose(_trace(fig, "Corrected (never saw this station)").y,
                               unseen["foF2"], equal_nan=True)
    assert not np.allclose(unseen["foF2"], seen["foF2"], equal_nan=True)
    assert "without this station" in vs.UNSEEN_CAPTION
    assert set(vs.MODELS) == {"seen", "unseen"}


@needs_data
def test_no_observations_still_draws_model():  # S6
    have = set(core.stations_with_obs(STORM, "foF2"))
    code = next(s.code for s in core.stations() if s.code not in have)
    df = core.station_series(code, STORM)
    assert not df["foF2_obs"].notna().any()      # render() shows st.info in this case
    fig = vs.series_figure(df, "foF2", STORM.hours[0])
    assert np.isfinite(np.asarray(_trace(fig, "PyIRI").y, float)).any()
    assert np.isfinite(np.asarray(_trace(fig, "Corrected").y, float)).any()
    t = vs.scores_table(core.station_scores(df), "foF2")
    assert t.iloc[0, 0] == "0" and (t.iloc[0, 1:] == "—").all()


@needs_data
def test_scores_table(storm_station):  # S7
    code, df = storm_station
    sc = core.station_scores(df)
    for param in ("foF2", "hmF2"):
        t = vs.scores_table(sc, param)
        r = sc.loc[param]
        u = style.unit(param)
        row = t.iloc[0]
        assert row["Hours with observations"] == str(int(r.n))
        assert row[f"RMSE PyIRI ({u})"] == f"{r.rmse_pyiri:.{style.DECIMALS[param]}f}"
        assert row["Error removed"] == f"{r.error_removed * 100:.1f}%"
        assert row["Error removed"].endswith("%")
        assert not any("nan" in str(v).lower() for v in row)


def test_scores_table_formats_missing():  # S7
    sc = pd.DataFrame({"n": [0, 5], "rmse_pyiri": [np.nan, 1.0], "rmse_model": [np.nan, 0.5],
                       "error_removed": [np.nan, 0.342], "bias_pyiri": [np.nan, -0.26],
                       "bias_model": [np.nan, 0.05]}, index=["foF2", "hmF2"])
    assert (vs.scores_table(sc, "foF2").iloc[0, 1:] == "—").all()
    row = vs.scores_table(sc, "hmF2").iloc[0]
    assert row["Error removed"] == "34.2%"
    assert row["Bias PyIRI (km)"] == "−0.3"


@needs_data
def test_fallback_shading(storm_station):  # S8
    _, df = storm_station
    assert not df["hmF2_corrected"].any()
    fig = vs.series_figure(df, "hmF2", STORM.hours[0], f107_81=_f81(STORM))
    rects = [s for s in fig.layout.shapes if s.type == "rect"]
    assert len(rects) == 1                        # one merged run
    assert rects[0].fillcolor == style.FALLBACK_FILL
    assert any(t.name and t.name.startswith("hmF2 not corrected") for t in fig.data)
    # foF2 never shades; a corrected period has no shading
    assert not [s for s in vs.series_figure(df, "foF2", STORM.hours[0]).layout.shapes
                if s.type == "rect"]
    code = core.stations_with_obs(QUIET, "hmF2")[0]
    q = core.station_series(code, QUIET)
    figq = vs.series_figure(q, "hmF2", QUIET.hours[0], f107_81=_f81(QUIET))
    assert not [s for s in figq.layout.shapes if s.type == "rect"]


def test_fallback_runs_merge():  # S8
    t = pd.date_range("2024-01-01", periods=8, freq="h")
    df = pd.DataFrame({"time": t, "hmF2_pyiri": [300.0] * 8,
                       "hmF2_corrected": [False, False, True, True, False, True, False, False]})
    df.loc[7, "hmF2_pyiri"] = np.nan                 # not shaded: PyIRI itself missing
    assert vs.fallback_runs(df, [200.0] * 8) == [(t[0], t[1]), (t[4], t[4]), (t[6], t[6])]


@needs_data
def test_labels_hemisphere_letters():  # S9
    stns = core.stations()
    sw = next(s for s in stns if s.lat < 0 and s.lon < 0)
    ne = next(s for s in stns if s.lat > 0 and s.lon > 0)
    a, b = vs.station_label(sw), vs.station_label(ne)
    assert a.startswith(sw.code + "  ") and a.endswith("S " + a.split(" ")[-1])
    assert "°S" in a and a.endswith("°W")
    assert "°N" in b and b.endswith("°E")
    for s in stns:
        assert vs.station_label(s) == f"{s.code}  {style.fmt_place(s.lat, s.lon)}"


@needs_data
def test_foF2_only_station_on_hmF2():  # S10
    fo_only = [c for c in core.stations_with_obs(QUIET, "foF2")
               if c not in core.stations_with_obs(QUIET, "hmF2")]
    assert fo_only
    df = core.station_series(fo_only[0], QUIET)
    assert not df["hmF2_obs"].notna().any()
    fig = vs.series_figure(df, "hmF2", QUIET.hours[5])
    assert len(fig.data) >= 3
    t = vs.scores_table(core.station_scores(df), "hmF2")
    assert t.iloc[0, 0] == "0" and (t.iloc[0, 1:] == "—").all()


@needs_data
def test_station_tab_renders():  # S1, S5, S6, S10 smoke
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "src", "iricoeff", "app", "main.py"),
                           default_timeout=180).run()
    assert not at.exception
    assert at.session_state["station_code"] == core.stations_with_obs(
        core.available_featured()[0], "foF2")[0]
    at.radio(key="station_model").set_value("unseen").run()
    assert not at.exception
    at.radio(key="param").set_value("hmF2").run()
    assert not at.exception


@needs_data
def test_missing_input_hours_not_shaded():  # S11
    p = core.check_period("2011-01-02", 1)
    code = core.stations()[0].code
    df = core.station_series(code, p)
    bad = df[~df["hmF2_corrected"].astype(bool) & df["hmF2_pyiri"].notna()]
    assert len(bad) and bad["hmF2"].isna().all()
    f81 = _f81(p)
    assert (f81 <= core.HMF2_LIMIT).all()
    fig = vs.series_figure(df, "hmF2", p.hours[0], f107_81=f81)
    assert not [s for s in fig.layout.shapes if s.type == "rect"]
    assert not any(t.name and "not corrected" in t.name for t in fig.data)
    assert vs.fallback_runs(df, f81) == []
    from unittest import mock
    with mock.patch.object(vs.core, "hour_summary",
                           return_value=core.hour_summary(bad["time"].iloc[0])):
        assert vs._fallback_note(bad["time"].iloc[0]) == \
            "hmF2 not corrected this hour: an input is missing."


@needs_data
def test_limit_hours_shaded_and_named():  # S11
    code = core.stations()[0].code
    df = core.station_series(code, STORM)
    fig = vs.series_figure(df, "hmF2", STORM.hours[0], f107_81=_f81(STORM))
    assert len([s for s in fig.layout.shapes if s.type == "rect"]) == 1
    assert str(int(core.HMF2_LIMIT)) in vs.NOT_CORRECTED_NAME
    assert any(t.name == vs.NOT_CORRECTED_NAME for t in fig.data)
    assert "above the model's limit" in vs._fallback_note(STORM.hours[0])
