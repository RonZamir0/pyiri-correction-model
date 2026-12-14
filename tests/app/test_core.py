"""The viewer's data layer against iricoeff.model and iricoeff.data.

Matrix rows C1 to C21 in docs/app-test-matrix.md. Tests that need the
driver file or the ionosonde labels are skipped without them.
"""
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from iricoeff import data, model
from iricoeff.app import core

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAVE_DRIVERS = os.path.exists(os.path.join(ROOT, "data", "drivers.parquet"))
HAVE_LABELS = os.path.isdir(os.path.join(ROOT, "data", "labels"))
needs_drivers = pytest.mark.skipif(not HAVE_DRIVERS, reason="data/drivers.parquet not present")
needs_labels = pytest.mark.skipif(not (HAVE_DRIVERS and HAVE_LABELS),
                                  reason="data/labels not present")

DAY_STORM = pd.Timestamp("2024-05-11 00:00")          # hmF2 fallback throughout
DAY_QUIET = pd.Timestamp("2019-03-01 00:00")          # 81-day F10.7 near 70


@pytest.fixture(scope="module", autouse=True)
def tmp_cache(tmp_path_factory):
    """Grids go to a temporary cache, never data/cache/app."""
    old = dict(core.paths)
    core.paths["cache"] = str(tmp_path_factory.mktemp("appcache"))
    core.clear_caches()
    yield core.paths["cache"]
    core.paths.update(old)
    core.clear_caches()


@pytest.fixture(scope="module")
def storm_grid():
    return core.global_grid(core.check_period(DAY_STORM, 1))


@pytest.fixture(scope="module")
def quiet_grid():
    return core.global_grid(core.check_period(DAY_QUIET, 1))


# ---------------------------------------------------------------- grid

@needs_drivers
def test_grid_equals_predict_at_cell_centres(storm_grid):                   # C1
    g = storm_grid
    ii, jj = np.array([0, 10, 17, 18, 35, 35]), np.array([0, 36, 5, 70, 71, 0])
    out = model.predict(core._ensemble(), g.hours, g.lat[ii], g.lon[jj], core.drivers())
    for k, (i, j) in enumerate(zip(ii, jj)):
        at = out.iloc[k * g.hours.size:(k + 1) * g.hours.size]
        for p in ("foF2", "hmF2"):
            np.testing.assert_allclose(g.values[p]["pyiri"][:, i, j], at[f"{p}_pyiri"],
                                       rtol=1e-9)
            np.testing.assert_allclose(g.values[p]["corrected"][:, i, j], at[p], rtol=1e-9)


@needs_drivers
def test_difference_is_corrected_minus_pyiri(storm_grid):                   # C2
    for p, v in storm_grid.values.items():
        np.testing.assert_array_equal(v["difference"], v["corrected"] - v["pyiri"])


def test_grid_axes():                                                        # C3
    lat, lon = core.grid_axes()
    assert lat[0] == -87.5 and lat[-1] == 87.5 and lat.size == 36
    assert lon[0] == -177.5 and lon[-1] == 177.5 and lon.size == 72
    assert (np.diff(lat) == 5).all() and (np.diff(lon) == 5).all()


@needs_drivers
def test_hmf2_fallback_in_storm(storm_grid):                                # C4
    assert not storm_grid.hmf2_corrected.any()
    assert np.all(storm_grid.values["hmF2"]["difference"] == 0)
    assert np.any(storm_grid.values["foF2"]["difference"] != 0)


@needs_drivers
def test_hmf2_corrected_when_quiet(quiet_grid):                             # C5
    assert quiet_grid.hmf2_corrected.all()
    assert np.any(quiet_grid.values["hmF2"]["difference"] != 0)


@needs_drivers
def test_missing_f107_day():                                                 # C6
    g = core.global_grid(core.check_period("2011-01-01", 1))
    assert np.isnan(g.values["foF2"]["pyiri"]).all()
    assert not g.hmf2_corrected.any()
    for h in g.hours:
        assert not core.hour_summary(h)["hmf2_corrected"]


@needs_drivers
def test_grid_cache_reused_and_rebuilt(tmp_path, monkeypatch, storm_grid):  # C7
    period = core.check_period(DAY_STORM, 1)
    files = sorted(os.listdir(core.paths["cache"]))
    core.clear_caches()                               # force a read back from disk
    again = core.global_grid(period)
    assert again is not storm_grid
    assert sorted(os.listdir(core.paths["cache"])) == files      # nothing rebuilt
    for p in storm_grid.values:
        for k in core.KINDS:
            np.testing.assert_array_equal(again.values[p][k], storm_grid.values[p][k])
    np.testing.assert_array_equal(again.hmf2_corrected, storm_grid.hmf2_corrected)


@needs_drivers
def test_changed_driver_file_is_reread_and_rekeyed(tmp_path, monkeypatch):  # C7
    """A driver file changed while the app runs gives grids from the new
    values under a new key, never the old values under the new key."""
    period = core.check_period(DAY_QUIET, 1)
    copy = tmp_path / "drivers.parquet"
    d = pd.read_parquet(core.paths["drivers"])
    d.to_parquet(copy)
    monkeypatch.setitem(core.paths, "drivers", str(copy))
    old_key = core._grid_key(period, core.GRID_STEP)
    old = core.global_grid(period)
    t = d.datetime.between("2019-01-01", "2019-03-01")
    d.loc[t, "ae"] = d.loc[t, "ae"] * 5 + 500              # a large change the model sees
    d.to_parquet(copy)
    os.utime(copy, ns=(1, os.stat(copy).st_mtime_ns + 10**9))
    new_key = core._grid_key(period, core.GRID_STEP)
    assert new_key != old_key
    new = core.global_grid(period)                         # no clear_caches(): must notice
    ref = model.predict(core._ensemble(), period.hours, new.lat[[30]], new.lon[[10]],
                        model.read_drivers(str(copy)))
    np.testing.assert_allclose(new.values["foF2"]["corrected"][:, 30, 10], ref.foF2, rtol=1e-9)
    assert not np.array_equal(new.values["foF2"]["corrected"], old.values["foF2"]["corrected"])
    core.clear_caches()


def test_grid_key_includes_the_hmf2_limit(monkeypatch):                      # C7
    if not HAVE_DRIVERS:
        pytest.skip("data/drivers.parquet not present")
    period = core.check_period(DAY_QUIET, 1)
    k1 = core._grid_key(period, core.GRID_STEP)
    ens = dict(core._ensemble())
    ens["manifest"] = {**ens["manifest"], "hmf2_max_f107_81": 60.0}
    monkeypatch.setattr(core, "_ensemble", lambda name="seen": ens)
    assert core._grid_key(period, core.GRID_STEP) != k1


@needs_drivers
@pytest.mark.parametrize("param", ["foF2", "hmF2"])
def test_color_range(storm_grid, quiet_grid, param):                        # C8
    for g in (storm_grid, quiet_grid):
        lo, hi = core.color_range(g, param, "pyiri")
        assert (lo, hi) == core.color_range(g, param, "corrected")
        v = g.values[param]
        both = np.concatenate([v["pyiri"].ravel(), v["corrected"].ravel()])
        assert lo == np.nanmin(both) and hi == np.nanmax(both)
        dlo, dhi = core.color_range(g, param, "difference")
        assert dlo == -dhi and dhi > 0
        assert np.nanmax(np.abs(v["difference"])) <= dhi
    with pytest.raises(ValueError):
        core.color_range(storm_grid, param, "ratio")


@needs_drivers
def test_check_period():                                                     # C9
    first, last = core.driver_range()
    for days in (0, 8, 1.5, True, -1):
        with pytest.raises(ValueError):
            core.check_period(DAY_STORM, days)
    with pytest.raises(ValueError, match="outside"):
        core.check_period(first - pd.Timedelta(days=1), 1)
    with pytest.raises(ValueError, match="outside"):
        core.check_period(last.floor("D") - pd.Timedelta(days=5), 7)
    with pytest.raises(ValueError, match="whole UT hour"):
        core.check_period("2024-05-11 00:30", 1)
    with pytest.raises(ValueError, match="Cannot read"):
        core.check_period("not a date", 1)
    p = core.check_period(first, 1)
    assert p.hours.size == 24 and p.start == first
    p = core.check_period(last.floor("D") - pd.Timedelta(days=6), 7)
    assert p.end == last and p.hours.size == 168
    assert core.check_period(DAY_STORM, 2.0).hours.size == 48


@needs_drivers
def test_driver_range():                                                     # C10
    d = core.drivers()
    first, last = core.driver_range()
    assert first == d.index.min() + pd.Timedelta(days=120) and last == d.index.max()
    model.features(d, pd.DatetimeIndex([first, last]))     # predictable at both ends


def test_featured_periods():                                                 # C11
    labels = [p.label for p in core.FEATURED]
    assert len(set(labels)) == len(labels) and labels[0].startswith("May 2024")
    for p in core.FEATURED:
        assert p.hours.size == 97
        assert p.start == p.start.floor("h")


@needs_drivers
def test_split_of():                                                         # C12
    assert core.split_of(core.FEATURED[0]) == ["test"]
    assert core.split_of(core.FEATURED[2]) == ["validation"]
    assert core.split_of(core.FEATURED[3]) == ["train"]
    assert core.split_of(core.check_period("2016-12-31", 3)) == ["train", "validation"]
    first, _ = core.driver_range()
    if first.year < 2010:                     # local snapshot: drivers from 1999
        assert core.split_of(core.check_period("2005-03-01", 2)) == ["outside"]
        assert core.split_of(core.check_period("2009-12-30", 4)) == ["train", "outside"]


# ---------------------------------------------------------------- stations

def _some_station(period):
    """A station with observations when the labels are present, else the first."""
    codes = core.stations_with_obs(period, "foF2") if HAVE_LABELS else []
    return core.station(codes[0] if codes else core.stations()[0].code)


@needs_drivers
def test_station_series_seen_equals_predict():                               # C13
    p = core.check_period(DAY_STORM, 1)
    s = _some_station(p)
    df = core.station_series(s.code, p)
    ref = model.predict(core._ensemble(), p.hours, [s.lat], [s.lon], core.drivers())
    assert list(df.columns) == ["time", "foF2_obs", "hmF2_obs", "foF2_pyiri", "foF2",
                                "hmF2_pyiri", "hmF2", "hmF2_corrected"]
    for c in ("time", "foF2_pyiri", "foF2", "hmF2_pyiri", "hmF2", "hmF2_corrected"):
        np.testing.assert_array_equal(df[c].to_numpy(), ref[c].to_numpy())


@needs_drivers
def test_station_series_unseen_uses_the_stations_fold():                     # C14
    p = core.check_period(DAY_STORM, 1)
    s = _some_station(p)
    un = core.station_series(s.code, p, "unseen")
    ref = model.predict(model.load(core.paths["weights"], f"fold{s.fold}"), p.hours,
                        [s.lat], [s.lon], core.drivers())
    np.testing.assert_array_equal(un.foF2.to_numpy(), ref.foF2.to_numpy())
    assert not np.array_equal(un.foF2, core.station_series(s.code, p).foF2)
    with pytest.raises(ValueError):
        core.station_series(s.code, p, "other")


@needs_labels
def test_observed_matches_the_dataset():                                     # C15
    s = core.stations()[0]
    year = next(y for y in range(2010, 2025)
                if os.path.exists(os.path.join(core.paths["labels"], f"{s.code}_{y}.parquet")))
    ref = data.load_labels([os.path.join(core.paths["labels"], f"{s.code}_{year}.parquet")],
                           year)[:, :, 0]
    p = core.Period(pd.Timestamp(year, 3, 1), pd.Timestamp(year, 3, 7, 23), "")
    got = core.observed(s.code, p)
    rows = ((p.hours - pd.Timestamp(year, 1, 1)) / pd.Timedelta(hours=1)).astype(int)
    for i, par in enumerate(("foF2", "hmF2")):
        np.testing.assert_array_equal(got[f"{par}_obs"].to_numpy(), ref[i, rows])
    # test years are shown, not blanked
    assert core.stations_with_obs(core.FEATURED[0], "foF2")


@needs_labels
def test_screened_station_years_are_blank():                                 # C15
    """Every station-year the dataset's screen drops is blank here too."""
    hits = []
    for s in core.stations()[:40]:
        for y in range(2010, 2025):
            path = os.path.join(core.paths["labels"], f"{s.code}_{y}.parquet")
            if not os.path.exists(path):
                continue
            obs = data.load_labels([path], y)
            hours = pd.date_range(f"{y}-01-01", f"{y}-12-31 23:00", freq="h")
            if data.screen(hours, obs, np.array([s.lon])):
                hits.append((s.code, y))
                assert np.isnan(core._station_year(s.code, y)).all()
    if not hits:
        pytest.skip("no screened station-year among the first 40 stations")


@needs_labels
def test_period_across_a_year_boundary():                                    # C16
    p = core.check_period("2016-12-30", 4)
    code = next(c for c in (s.code for s in core.stations())
                if all(os.path.exists(os.path.join(core.paths["labels"], f"{c}_{y}.parquet"))
                       for y in (2016, 2017)))
    df = core.station_series(code, p)
    assert len(df) == 96 and (df.time.diff().dropna() == pd.Timedelta(hours=1)).all()
    obs = df.set_index("time").foF2_obs
    assert obs.loc["2016"].notna().any() and obs.loc["2017"].notna().any()


def test_station_scores_by_hand():                                           # C17
    df = pd.DataFrame({"foF2_obs": [5.0, 6.0, np.nan, 8.0],
                       "foF2_pyiri": [6.0, 8.0, 7.0, 8.0],
                       "foF2": [5.5, 6.0, 7.0, 7.0],
                       "hmF2_obs": [np.nan] * 4, "hmF2_pyiri": [300.0] * 4,
                       "hmF2": [310.0] * 4})
    sc = core.station_scores(df)
    f = sc.loc["foF2"]
    assert f.n == 3
    assert f.rmse_pyiri == pytest.approx(np.sqrt((1 + 4 + 0) / 3))
    assert f.rmse_model == pytest.approx(np.sqrt((0.25 + 0 + 1) / 3))
    assert f.error_removed == pytest.approx(1 - 1.25 / 5)
    assert f.bias_pyiri == pytest.approx((-1 - 2 + 0) / 3)
    assert f.bias_model == pytest.approx((-0.5 + 0 + 1) / 3)
    h = sc.loc["hmF2"]
    assert h.n == 0 and np.isnan(h[["rmse_pyiri", "rmse_model", "error_removed",
                                    "bias_pyiri", "bias_model"]].astype(float)).all()


@needs_drivers
def test_driver_series_matches_the_model_inputs():                           # C18
    p = core.FEATURED[0]
    ds = core.driver_series(p, pad_hours=24)
    assert ds.index[0] == p.start - pd.Timedelta(hours=24) and ds.index[-1] == p.end
    X, g = model.features(core.drivers(), ds.index)
    g = list(g)
    np.testing.assert_array_equal(ds.f107, X[:, g.index("f107")])
    np.testing.assert_array_equal(ds.f107_81, X[:, g.index("f107_81")])
    raw = core.drivers().reindex(ds.index)
    for c in ("kp", "dst", "ae"):
        np.testing.assert_array_equal(ds[c], raw[c])
    # padding never reaches before the first predictable hour
    first, _ = core.driver_range()
    assert core.driver_series(core.check_period(first, 1), 24).index[0] == first


@needs_drivers
def test_hour_summary_matches_driver_series():                               # C19
    p = core.FEATURED[2]
    ds = core.driver_series(p)
    for h in p.hours[::13]:
        s = core.hour_summary(h)
        for c in ("kp", "dst", "ae", "f107", "f107_81"):
            assert s[c] == ds.loc[h, c]
    assert core.HMF2_LIMIT == core.hmf2_limit()
    assert not core.hour_summary(DAY_STORM)["hmf2_corrected"]
    assert core.hour_summary(DAY_QUIET)["hmf2_corrected"]


def test_stations_match_the_split_file():                                    # C20
    st = core.stations()
    with open(core.paths["splits"], encoding="utf-8") as fh:
        spec = json.load(fh)["station"]["stations"]
    assert len(st) == 103 and [s.code for s in st] == sorted(s.code for s in st)
    for s in st:
        assert spec[s.code]["admitted"]
        assert (s.lat, s.lon, s.fold) == (spec[s.code]["lat"], spec[s.code]["lon"],
                                          spec[s.code]["fold"])
    with pytest.raises(ValueError):
        core.station("NOPE")


@needs_labels
@pytest.mark.parametrize("param", ["foF2", "hmF2"])
def test_stations_with_obs(param):                                           # C21
    p = core.FEATURED[0]
    codes = core.stations_with_obs(p, param)
    assert codes and set(codes) <= {s.code for s in core.stations()}
    for c in codes:
        assert core.observed(c, p)[f"{param}_obs"].notna().any()
