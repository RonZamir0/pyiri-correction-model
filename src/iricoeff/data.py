"""The dataset: hourly ionosonde labels, PyIRI as shipped, and the basis.

``load()`` returns the stations admitted by ``splits/v4.json``, in
alphabetical order with their positions, on the hourly grid 2010 to 2024:

    hours           DatetimeIndex, every UT hour
    obs, pyiri      (param, hour, station) float32, foF2 in MHz, hmF2 in km
    fsh             (month, UT hour, station, mode) float32, the spherical-
                    harmonic basis at degree 8, month index
                    (year - 2010) * 12 + month - 1
    codes, lat, lon station codes and geographic positions
    spec            the split file

The first call builds these from ``data/labels`` and ``data/drivers.parquet``
(a few minutes, mostly PyIRI's magnetic coordinate transform) and caches
them under ``data/cache/``. Later calls read the cache, which is rebuilt if
the stations, the label files or the driver file change.

Two filters apply on every load:

- Station-years whose autoscaled foF2 is not physical (more than 20% of
  daytime hours below 2 MHz) are blanked; each one dropped is logged.
- With ``lock_test=True`` (the default), every label in a test year (2023,
  2024) is blanked, so training and validation can never read them.

Labels: the median of each station's soundings within 7.5 minutes of the
whole hour, keeping foF2 1 to 20 MHz and hmF2 150 to 600 km. Autoscaled
records outside those bounds (for example foF2 = 110 MHz) are rare but
would dominate a squared loss.

    python -m iricoeff.data          # build the cache and print a summary
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from . import basis
from . import splits as sp
from .model import ROOT, features, read_drivers
from .network import N_MODES, PARAMS

SPLITS = os.path.join(ROOT, "splits", "v4.json")
LABELS = os.path.join(ROOT, "data", "labels")
DRIVERS = os.path.join(ROOT, "data", "drivers.parquet")
CACHE = os.path.join(ROOT, "data", "cache")
BOUNDS = {"foF2": (1.0, 20.0), "hmF2": (150.0, 600.0)}
WINDOW = pd.Timedelta("7.5min")
SCREEN_MHZ, SCREEN_SHARE, SCREEN_MIN_HOURS = 2.0, 0.20, 50


def load_labels(paths: list[str], year: int) -> np.ndarray:
    """Hourly labels of one year from label files, (param, hour of year, file)."""
    n_hours = (dt.datetime(year + 1, 1, 1) - dt.datetime(year, 1, 1)).days * 24
    start = pd.Timestamp(year, 1, 1)
    obs = np.full((len(PARAMS), n_hours, len(paths)), np.nan)
    for s, path in enumerate(paths):
        df = pd.read_parquet(path)
        hour = df.datetime.dt.round("h")
        df = df[(df.datetime - hour).abs() <= WINDOW].assign(hour=hour)
        for i, p in enumerate(PARAMS):
            if p not in df:
                continue
            lo, hi = BOUNDS[p]
            ok = df[p].between(lo, hi)
            med = df[ok].groupby("hour")[p].median()
            idx = ((med.index - start) / pd.Timedelta("1h")).astype(int)
            good = (idx >= 0) & (idx < n_hours)
            obs[i, idx[good], s] = med.values[good]
    return obs


def pyiri_shipped(year: int, lat, lon, f107_daily: np.ndarray):
    """PyIRI as shipped on the hourly grid of one year, and each month's basis.

    PyIRI blends two months' coefficients for each day and takes that day's
    F10.7. Returns pyiri (param, hour of year, station) and a dict
    {(year, month): F_SH (mode, UT, station)} at the full basis.
    """
    ut = np.arange(24.0)
    ops = {}

    def op(ym):
        if ym not in ops:
            ops[ym] = basis.build(*ym, ut, lat, lon, params=PARAMS,
                                  lmax=basis.LMAX_FULL)
        return ops[ym]

    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    pyiri = np.empty((len(PARAMS), len(days) * 24, lat.size))
    months = set()
    for d, day in enumerate(days):
        m1, m2, fr1, fr2 = basis.months_for_day(day.year, day.month, day.day)
        pyiri[:, d * 24:(d + 1) * 24] = basis.predict_day(op(m1), op(m2), fr1,
                                                          fr2, f107_daily[d])
        months.add((day.year, day.month))
    return pyiri, {ym: op(ym).F_SH for ym in months}


def build(labels, codes, lat, lon, drivers, years, log=print):
    """hours, obs, pyiri (param, hour, station) and fsh (month, UT, station,
    mode) over the given years, from the label files and the driver file."""
    hours = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h")
    obs = np.full((len(PARAMS), hours.size, len(codes)), np.nan)
    pyiri = np.full_like(obs, np.nan)
    fsh = np.empty((len(years) * 12, 24, len(codes), N_MODES), dtype=np.float32)
    drv = pd.read_parquet(drivers).set_index("datetime").reindex(hours)
    off = 0
    for year in years:
        n = int(((hours >= f"{year}-01-01") & (hours < f"{year + 1}-01-01")).sum())
        cols = [i for i, c in enumerate(codes)
                if os.path.exists(os.path.join(labels, f"{c}_{year}.parquet"))]
        if cols:
            paths = [os.path.join(labels, f"{codes[i]}_{year}.parquet") for i in cols]
            obs[:, off:off + n, cols] = load_labels(paths, year)
        f107 = drv.f107.values[off:off + n].reshape(-1, 24)[:, 0]
        p, F = pyiri_shipped(year, lat, lon, f107)
        pyiri[:, off:off + n] = p
        for (y, m), F_SH in F.items():
            fsh[(y - years[0]) * 12 + m - 1] = F_SH[:N_MODES].transpose(1, 2, 0)
        off += n
        log(f"  loaded {year}")
    return hours, obs, pyiri, fsh


def stations(spec: dict):
    st = spec["station"]["stations"]
    codes = sorted(c for c, s in st.items() if s["admitted"])
    return (codes, np.array([st[c]["lat"] for c in codes]),
            np.array([st[c]["lon"] for c in codes]))


def screen(hours, obs, lon):
    """(station index, year, share) for each station-year with more than
    SCREEN_SHARE of its daytime (10 to 14 local time) foF2 below SCREEN_MHZ."""
    lt = (hours.hour.to_numpy()[:, None] + lon[None, :] / 15.0) % 24
    day = (lt >= 10) & (lt <= 14)
    out = []
    for y in np.unique(hours.year):
        rows = hours.year == y
        f, d = obs[0][rows], day[rows]
        have = d & np.isfinite(f)
        n = have.sum(0)
        low = (have & (np.nan_to_num(f, nan=99.0) < SCREEN_MHZ)).sum(0)
        for c in np.flatnonzero((n >= SCREEN_MIN_HOURS) & (low > SCREEN_SHARE * n)):
            out.append((int(c), int(y), float(low[c] / n[c])))
    return out


def _key(codes, labels, drivers, years) -> str:
    h = hashlib.sha256(json.dumps([codes, list(years)]).encode())
    for f in sorted(os.listdir(labels)):
        if f.endswith(".parquet") and f[:-8].rsplit("_", 1)[0] in codes:
            h.update(f"{f} {os.path.getsize(os.path.join(labels, f))}".encode())
    h.update(f"{os.path.getsize(drivers)} {os.path.getmtime(drivers)}".encode())
    return h.hexdigest()[:16]


def load(splits=SPLITS, labels=LABELS, drivers=DRIVERS, cache=CACHE,
         lock_test: bool = True, log=print):
    """hours, obs, pyiri, fsh, codes, lat, lon, spec; see the module docstring."""
    spec = sp.load(splits)
    codes, lat, lon = stations(spec)
    years = range(spec["years"][0], spec["years"][1] + 1)
    if not os.path.isdir(labels) or not os.path.exists(drivers):
        raise FileNotFoundError(f"need {labels}/ and {drivers}; see README.md, "
                                "'Get the data'")
    path = os.path.join(cache, _key(codes, labels, drivers, years))
    if not os.path.exists(os.path.join(path, "fsh.npy")):
        t0 = time.time()
        log(f"building the data cache {path} ({len(codes)} stations, "
            f"{years[0]} to {years[-1]}); this takes a few minutes, once")
        hours, obs, pyiri, fsh = build(labels, codes, lat, lon, drivers, years, log)
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "obs.npy"), obs.astype(np.float32))
        np.save(os.path.join(path, "pyiri.npy"), pyiri.astype(np.float32))
        np.save(os.path.join(path, "fsh.npy"), fsh)
        with open(os.path.join(path, "manifest.json"), "w", encoding="utf-8",
                  newline="\n") as fh:
            json.dump({"splits": splits, "labels": labels, "drivers": drivers,
                       "codes": codes, "years": [years[0], years[-1]]}, fh, indent=1)
        log(f"built in {(time.time() - t0) / 60:.1f} min")
    hours = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h")
    obs = np.load(os.path.join(path, "obs.npy"))
    pyiri = np.load(os.path.join(path, "pyiri.npy"))
    fsh = np.load(os.path.join(path, "fsh.npy"), mmap_mode="r")
    for c, y, share in screen(hours, obs, lon):
        obs[:, hours.year == y, c] = np.nan
        log(f"label screen: dropped {codes[c]} {y}, daytime foF2 below "
            f"{SCREEN_MHZ:g} MHz in {share:.0%} of hours")
    if lock_test:
        lab = sp.time_labels(spec, "year", hours).to_numpy()
        locked = hours.year.isin(spec["year"][sp.TEST]) | (lab == sp.TEST)
        obs[:, locked] = np.nan
        assert not np.isfinite(obs[:, locked]).any()
    return hours, obs, pyiri, fsh, codes, lat, lon, spec


def inputs(hours: pd.DatetimeIndex, drivers=DRIVERS):
    """The network's 61 inputs per hour, unstandardized, and their groups."""
    return features(read_drivers(drivers), hours)


def local_time(hours: pd.DatetimeIndex, lon) -> np.ndarray:
    """Whole local-time hour (0 to 23) of every hour at every station."""
    return (np.floor(hours.hour.values[:, None] + np.asarray(lon)[None, :] / 15.0)
            % 24).astype(int)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    hours, obs, pyiri, fsh, codes, lat, lon, spec = load()
    X, groups = inputs(hours)
    for i, p in enumerate(PARAMS):
        have = np.isfinite(obs[i] - pyiri[i]).sum(0)
        print(f"{p}: station-hours outside the test years {int(have.sum())}, "
              f"per station min {have.min()} median {int(np.median(have))}")
    print(f"stations {len(codes)}, hours {hours.size}, hours without PyIRI "
          f"{int((~np.isfinite(pyiri).all((0, 2))).sum())}, hours with a missing input "
          f"{int((~np.isfinite(X).all(1)).sum())}, inputs {X.shape[1]}, "
          f"fsh {fsh.shape}")


if __name__ == "__main__":
    main()
