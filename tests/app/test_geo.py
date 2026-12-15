"""Tests of iricoeff.app.geo (matrix rows G1-G4). Expectations come from PyIRI."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest
import PyIRI
import PyIRI.igrf_library as igrf
import PyIRI.main_library as ml

from iricoeff.app import geo

HOURS = [
    "2024-06-21 12:00", "2024-03-20 03:00", "2024-09-22 15:00",
    "2024-12-21 00:00", "2024-05-11 23:00", "2024-02-29 06:00",
    "2011-01-02 00:00",
]


def pyiri_sun(hour):
    t = pd.Timestamp(hour).to_pydatetime()
    lon, lat = ml.subsolar_point(ml.juldat(t))
    return lat, lon


def lon_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


@pytest.mark.parametrize("hour", HOURS)
def test_g1_subsolar_equals_pyiri(hour):
    lat, lon = geo.subsolar_point(hour)
    plat, plon = pyiri_sun(hour)
    assert lat == pytest.approx(plat, abs=1e-9)
    assert lon_diff(lon, plon) < 1e-9
    assert -180 <= lon <= 180


def test_g1_seasons_and_noon():
    assert geo.subsolar_point("2024-06-21 12:00")[0] == pytest.approx(23.4, abs=0.3)
    assert geo.subsolar_point("2024-12-21 12:00")[0] == pytest.approx(-23.4, abs=0.3)
    assert abs(geo.subsolar_point("2024-03-20 12:00")[0]) < 1.0
    assert abs(geo.subsolar_point("2024-09-22 12:00")[0]) < 1.0
    for d in ["2024-03-20", "2024-06-21", "2024-09-22", "2024-12-21"]:
        # equation of time is at most ~4 degrees of longitude
        assert abs(geo.subsolar_point(f"{d} 12:00")[1]) < 5.0


def test_g1_accepts_timestamp_datetime_string():
    a = geo.subsolar_point("2024-06-21 12:00")
    assert geo.subsolar_point(pd.Timestamp("2024-06-21 12:00")) == a
    assert geo.subsolar_point(dt.datetime(2024, 6, 21, 12)) == a
    assert geo.subsolar_point(pd.Timestamp("2024-06-21 12:00", tz="UTC")) == a


@pytest.mark.parametrize("hour", HOURS)
def test_g2_terminator_zenith_90(hour):
    lon, lat = geo.terminator(hour)
    assert lon.shape == lat.shape
    ok = np.isfinite(lon) & np.isfinite(lat)
    assert ok.sum() > 300
    slat, slon = pyiri_sun(hour)
    z = np.array([ml.solar_zenith(slon, slat, float(x), float(y))
                  for x, y in zip(lon[ok], lat[ok])]).ravel()
    assert np.all(np.abs(z - 90.0) <= 0.5)


def test_g2_equinox_works_and_covers_both_hemispheres():
    # subsolar latitude near 0: no division blow-up, line spans pole to pole
    lon, lat = geo.terminator("2024-03-20 03:06")
    assert np.isfinite(lat[np.isfinite(lon)]).all()
    assert np.nanmax(lat) > 80 and np.nanmin(lat) < -80


@pytest.mark.parametrize("hour", HOURS)
def test_g3_no_segment_over_180(hour):
    lon, lat = geo.terminator(hour)
    assert np.nanmax(np.abs(lon)) <= 180.0
    fin = np.isfinite(lon)
    both = fin[:-1] & fin[1:]
    assert np.all(np.abs(np.diff(lon))[both] <= 180.0)
    # NaN is present exactly when the line crosses +-180, and then it
    # reaches the map edge on both sides
    if np.isnan(lon).any():
        k = np.flatnonzero(np.isnan(lon))
        for i in k:
            assert abs(lon[i - 1]) == 180.0 and abs(lon[i + 1]) == 180.0
            assert lon[i - 1] == -lon[i + 1]
            assert lat[i - 1] == lat[i + 1]


def test_g3_wrap_present_when_sun_near_antimeridian():
    lon, _ = geo.terminator("2024-06-21 00:00")
    assert np.isnan(lon).sum() >= 1
    assert 180.0 in np.abs(lon)


def test_terminator_n_and_edge_hours():
    for h in ["2024-06-21 00:00", "2024-06-21 23:00", "2024-02-29 00:00"]:
        for n in (91, 361, 721):
            lon, lat = geo.terminator(h, n=n)
            assert n <= lon.size <= n + 8


def _inc_at(when, lon, lat):
    d = ml.decimal_year(pd.Timestamp(when).to_pydatetime())
    return igrf.inclination(PyIRI.coeff_dir, d, np.asarray(lon, float),
                            np.asarray(lat, float), 300.0, only_inc=True)


@pytest.mark.parametrize("when", ["2010-01-01 00:00", "2024-05-11 06:00",
                                  "2024-02-29 23:00"])
def test_g4_dip_equator(when):
    lon, lat = geo.dip_equator(when)
    assert lon.shape == lat.shape == (361,)
    assert lon[0] == -180 and lon[-1] == 180
    assert np.allclose(np.diff(lon), 1.0)
    assert np.isfinite(lat).all()
    assert np.abs(lat).max() <= 15.0
    assert np.abs(_inc_at(when, lon, lat)).max() < 0.5


def test_g4_changes_between_years():
    _, a = geo.dip_equator("2010-06-01")
    _, b = geo.dip_equator("2024-06-01")
    assert np.abs(a - b).max() > 0.05


@pytest.mark.parametrize("step", [0.5, 2.0, 5.0, 7.0])
def test_dip_equator_step(step):
    lon, lat = geo.dip_equator("2020-07-01", step=step)
    assert lon[0] == -180 and lon[-1] >= 180 - step
    assert np.allclose(np.diff(lon), step)
    assert np.abs(_inc_at("2020-07-01", lon, lat)).max() < 0.5


def test_dip_equator_cache_by_decimal_year():
    a = geo.dip_equator("2020-03-01 00:00")
    b = geo.dip_equator("2020-03-01 05:00")  # same 0.01 year bucket
    assert np.array_equal(a[1], b[1])
    a[1][:] = 99.0  # mutating a result must not corrupt the cache
    assert np.abs(geo.dip_equator("2020-03-01 00:00")[1]).max() < 15
