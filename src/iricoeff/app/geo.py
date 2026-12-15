"""Map geometry for the viewer: subsolar point, day/night line, dip equator.

Contract: docs/app-spec.md ("Overlays" under View 1, and the ``geo.py`` API).
No Streamlit import; pure numpy/pandas on top of PyIRI's own functions, so the
geometry agrees with the model. Times are UT (naive timestamps are UT).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import PyIRI
import PyIRI.igrf_library as _igrf
import PyIRI.main_library as _ml

_ALT_KM = 300.0


def _to_utc_datetime(when):
    ts = pd.Timestamp(when)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_pydatetime()


def _wrap180(lon):
    return (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0


def subsolar_point(hour) -> tuple[float, float]:
    """(lat, lon) of the subsolar point in degrees, lon in -180..180."""
    jd = _ml.juldat(_to_utc_datetime(hour))
    lon, lat = _ml.subsolar_point(jd)  # PyIRI returns (lon, lat)
    return float(lat), float(_wrap180(lon))


def terminator(hour, n=361) -> tuple[np.ndarray, np.ndarray]:
    """(lon, lat) of the day/night line (solar zenith 90 deg at the ground).

    The line is the great circle 90 deg from the subsolar point. It is split
    where it crosses +-180 deg: exact crossing points at -180/+180 are
    inserted and a NaN separates the pieces, so the line never jumps across
    the plot.
    """
    lat0, lon0 = subsolar_point(hour)
    la0 = np.deg2rad(lat0)
    b = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)
    lat = np.arcsin(np.clip(np.cos(la0) * np.cos(b), -1.0, 1.0))
    dlon = np.arctan2(np.sin(b) * np.cos(la0), -np.sin(la0) * np.sin(lat))
    lon = _wrap180(lon0 + np.rad2deg(dlon))
    lat = np.rad2deg(lat)
    # close the curve, then start just after the first +-180 crossing
    lon = np.append(lon, lon[0])
    lat = np.append(lat, lat[0])
    jumps = np.flatnonzero(np.abs(np.diff(lon)) > 180.0)
    if jumps.size == 0:
        return lon, lat
    start = jumps[0] + 1
    lon = np.concatenate([lon[start:-1], lon[:start]])
    lat = np.concatenate([lat[start:-1], lat[:start]])
    lon = np.append(lon, lon[0])
    lat = np.append(lat, lat[0])
    out_lon, out_lat = [lon[0]], [lat[0]]
    for i in range(len(lon) - 1):
        x0, x1 = lon[i], lon[i + 1]
        if abs(x1 - x0) > 180.0:
            # crossing: unwrap x1 toward x0 and interpolate the latitude
            x1u = x1 + 360.0 if x0 > 0 else x1 - 360.0
            edge = 180.0 if x0 > 0 else -180.0
            f = (edge - x0) / (x1u - x0)
            ye = lat[i] + f * (lat[i + 1] - lat[i])
            out_lon += [edge, np.nan, -edge]
            out_lat += [ye, np.nan, ye]
        out_lon.append(x1)
        out_lat.append(lat[i + 1])
    return np.asarray(out_lon), np.asarray(out_lat)


def _decimal_year(when) -> float:
    return float(_ml.decimal_year(_to_utc_datetime(when)))


def _inc(date_decimal, lon, lat):
    return np.asarray(
        _igrf.inclination(PyIRI.coeff_dir, date_decimal, lon, lat, _ALT_KM,
                          only_inc=True), dtype=float)


@lru_cache(maxsize=64)
def _dip_equator_cached(year_key: float, step: float):
    lons = np.arange(-180.0, 180.0 + step / 2.0, step)
    lons = np.clip(lons, -180.0, 180.0)
    grid = np.arange(-30.0, 30.0 + 1e-9, 1.0)
    nl, ng = lons.size, grid.size
    inc = _inc(year_key, np.repeat(lons, ng), np.tile(grid, nl)).reshape(nl, ng)
    # first sign change (inclination rises with latitude near the equator)
    sign = inc[:, :-1] * inc[:, 1:] <= 0
    has = sign.any(axis=1)
    j = np.argmax(sign, axis=1)
    r = np.arange(nl)
    i0, i1 = inc[r, j], inc[r, j + 1]
    slope = (i1 - i0) / 1.0
    slope = np.where(np.abs(slope) < 1e-9, 1.0, slope)
    lat = grid[j] - i0 / slope
    # a few secant/Newton refinements with fresh IGRF evaluations
    for _ in range(3):
        lat = np.clip(lat, -30.0, 30.0)
        lat = lat - _inc(year_key, lons, lat) / slope
    lat = np.where(has, lat, np.nan)
    lons.setflags(write=False)
    lat.setflags(write=False)
    return lons, lat


def dip_equator(when, step=1.0) -> tuple[np.ndarray, np.ndarray]:
    """(lon, lat) of the dip equator: IGRF inclination 0 at 300 km.

    lon runs from -180 to 180 every ``step`` degrees. Cached per decimal year
    rounded to 0.01 (and step).
    """
    year_key = round(_decimal_year(when), 2)
    lon, lat = _dip_equator_cached(year_key, float(step))
    return lon.copy(), lat.copy()
