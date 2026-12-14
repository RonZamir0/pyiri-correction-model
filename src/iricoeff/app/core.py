"""The viewer's data layer: periods, global grids, stations and drivers.

Every number the app shows comes from here, and every model value comes
from ``iricoeff.model.predict``: this module only arranges its output, so
the app can never disagree with the command line. No Streamlit import, so
it can be tested and used on its own. See docs/app-spec.md.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
import threading

import numpy as np
import pandas as pd

from .. import data, model
from .. import splits as sp
from ..network import PARAMS

MAX_DAYS = 7
GRID_STEP = 5.0
KINDS = ("pyiri", "corrected", "difference")
CACHE_DIR = os.path.join(model.ROOT, "data", "cache", "app")
GRID_FORMAT = 2                      # bump to invalidate cached grids
_SPLIT_NAMES = {sp.TRAIN: "train", sp.VAL: "validation", sp.TEST: "test"}

# Paths, overridable for tests (call clear_caches() after changing them).
paths = {"weights": model.DEFAULT_WEIGHTS, "drivers": model.DEFAULT_DRIVERS,
         "labels": data.LABELS, "splits": data.SPLITS, "cache": CACHE_DIR}


def clear_caches() -> None:
    for f in (_load_drivers, _ensemble, _spec, stations, _station_year,
              _stations_with_obs, _global_grid):
        f.cache_clear()


# ---------------------------------------------------------------- periods

@dataclasses.dataclass(frozen=True)
class Period:
    start: pd.Timestamp
    end: pd.Timestamp
    label: str

    @property
    def hours(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start, self.end, freq="h")


def _storm(label: str, peak: str) -> Period:
    t = pd.Timestamp(peak)
    return Period(t - pd.Timedelta(hours=24), t + pd.Timedelta(hours=72), label)


FEATURED = [
    _storm("May 2024 storm (Kp 9)", "2024-05-11 00:00"),
    _storm("October 2024 storm (Kp 8.7)", "2024-10-10 21:00"),
    _storm("September 2017 storm (Kp 8.3)", "2017-09-08 12:00"),
    _storm("March 2015 St. Patrick's Day storm (Kp 7.7)", "2015-03-17 12:00"),
    Period(pd.Timestamp("2019-12-27 00:00"), pd.Timestamp("2019-12-31 00:00"),
           "Quiet days, December 2019 (Kp ≤ 0.7)"),
]


def _drivers_stat() -> tuple[str, int, int]:
    """The driver file's path, size and modification time: what identifies
    its contents for every cache here."""
    path = paths["drivers"]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no driver file {path}; download the indices with python -m "
            "iricoeff.fetch_drivers (README.md, 'Get the data')")
    st = os.stat(path)
    return path, st.st_size, st.st_mtime_ns


@functools.lru_cache(maxsize=2)
def _load_drivers(path: str, size: int, mtime_ns: int) -> pd.DataFrame:
    return model.read_drivers(path)


def drivers() -> pd.DataFrame:
    """The driver file, reread whenever it changes on disk."""
    return _load_drivers(*_drivers_stat())


def driver_range() -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last hour the model can predict with the driver file."""
    idx = drivers().index
    return idx.min() + pd.Timedelta(hours=model.PAD_HOURS), idx.max()


def check_period(start, days, label: str = "Custom period") -> Period:
    """A Period of ``days`` whole days from ``start``, or ValueError with a
    sentence fit to show the user."""
    if isinstance(days, bool) or not float(days).is_integer():
        raise ValueError(f"The length must be a whole number of days, not {days}.")
    days = int(days)
    if not 1 <= days <= MAX_DAYS:
        raise ValueError(f"Choose from 1 to {MAX_DAYS} days ({days} given).")
    try:
        start = pd.Timestamp(start)
    except (ValueError, TypeError):
        raise ValueError(f"Cannot read the start time {start!r}.") from None
    if start.tz is not None:
        start = start.tz_convert("UTC").tz_localize(None)
    if start != start.floor("h"):
        raise ValueError("The start must be a whole UT hour.")
    end = start + pd.Timedelta(hours=24 * days - 1)
    first, last = driver_range()
    if start < first or end > last:
        raise ValueError(
            f"The model can show {first:%Y-%m-%d} to {last:%Y-%m-%d} with the "
            f"indices in {os.path.basename(paths['drivers'])}; "
            f"{start:%Y-%m-%d} + {days} day{'s' * (days > 1)} is outside that.")
    return Period(start, end, label)


@dataclasses.dataclass(frozen=True)
class Context:
    """What every view draws: the sidebar's choices (see main.py)."""
    period: Period
    param: str                       # "foF2" or "hmF2"
    hour: pd.Timestamp               # inside period


def available_featured() -> list[Period]:
    first, last = driver_range()
    return [p for p in FEATURED if p.start >= first and p.end <= last]


@functools.lru_cache(maxsize=1)
def _spec() -> dict:
    return sp.load(paths["splits"])


def split_of(period: Period) -> list[str]:
    """Which parts of the data the period's years belong to, in the order
    train, validation, test, outside (years beyond the dataset's, e.g.
    before 2010, whose data nothing ever used)."""
    spec = _spec()
    lo, hi = spec["years"]
    found = set()
    for y in set(period.hours.year):
        found.add("outside" if not lo <= y <= hi else
                  sp.TEST if y in spec["year"][sp.TEST] else
                  sp.VAL if y in spec["year"][sp.VAL] else sp.TRAIN)
    return [_SPLIT_NAMES.get(k, k) for k in (sp.TRAIN, sp.VAL, sp.TEST, "outside")
            if k in found]


# ---------------------------------------------------------------- model

@functools.lru_cache(maxsize=8)
def _ensemble(name: str = "seen") -> dict:
    return model.load(paths["weights"], name)


def hmf2_limit() -> float:
    return float(_ensemble()["manifest"]["hmf2_max_f107_81"])


HMF2_LIMIT = 157.0                    # models/v1; test_core checks it against the manifest


# ---------------------------------------------------------------- global grid

@dataclasses.dataclass
class Grid:
    hours: pd.DatetimeIndex
    lat: np.ndarray
    lon: np.ndarray
    values: dict
    hmf2_corrected: np.ndarray


def grid_axes(step: float = GRID_STEP) -> tuple[np.ndarray, np.ndarray]:
    return (np.arange(-90 + step / 2, 90, step), np.arange(-180 + step / 2, 180, step))


def _grid_key(period: Period, step: float) -> str:
    ens = _ensemble()
    files = ens["manifest"]["ensemble"]["files"] if ens["manifest"] else ens["paths"]
    limit = (ens["manifest"] or {}).get("hmf2_max_f107_81")
    _, size, mtime_ns = _drivers_stat()
    blob = json.dumps([GRID_FORMAT, str(period.start), str(period.end), step, files,
                       limit, size, mtime_ns], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def global_grid(period: Period, step: float = GRID_STEP) -> Grid:
    """PyIRI, corrected and difference for both parameters on a global grid,
    every hour of the period. Cached on disk (about 10 s to build once) and
    in memory. Treat the arrays as read-only."""
    return _global_grid(period.start, period.end, step, _grid_key(period, step))


@functools.lru_cache(maxsize=8)
def _global_grid(start, end, step, key) -> Grid:
    """Keyed by the cache key too, so a changed driver file or model is
    never answered from memory."""
    period = Period(start, end, "")
    lat, lon = grid_axes(step)
    hours = period.hours
    path = os.path.join(paths["cache"], f"grid_{key}.npz")
    if os.path.exists(path):
        z = np.load(path)
        raw = {k: z[k] for k in z.files}
    else:
        LA, LO = np.meshgrid(lat, lon, indexing="ij")
        out = model.predict(_ensemble(), hours, LA.ravel(), LO.ravel(), drivers())
        # predict stacks location after location, each with every hour
        shape = (LA.size, hours.size)

        def cube(col):
            return out[col].to_numpy().reshape(shape).T.reshape(hours.size, *LA.shape)
        raw = {f"{p}_{k}": cube(f"{p}_pyiri" if k == "pyiri" else p)
               for p in PARAMS for k in ("pyiri", "corrected")}
        raw["hmf2_corrected"] = cube("hmF2_corrected").reshape(hours.size, -1).all(1)
        os.makedirs(paths["cache"], exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp.npz"   # safe in parallel
        np.savez(tmp, **raw)
        os.replace(tmp, path)
    values = {}
    for p in PARAMS:
        pyiri, corr = raw[f"{p}_pyiri"], raw[f"{p}_corrected"]
        values[p] = {"pyiri": pyiri, "corrected": corr, "difference": corr - pyiri}
    return Grid(hours, lat, lon, values, raw["hmf2_corrected"].astype(bool))


def color_range(grid: Grid, param: str, kind: str) -> tuple[float, float]:
    """One colour range for every hour of the grid. PyIRI and corrected
    share theirs; the difference's is symmetric about 0."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    v = grid.values[param]
    if kind == "difference":
        d = v["difference"]
        m = float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else 0.0
        m = m if m > 0 else 1.0
        return -m, m
    both = np.concatenate([v["pyiri"].ravel(), v["corrected"].ravel()])
    both = both[np.isfinite(both)]
    if both.size == 0:
        return 0.0, 1.0
    lo, hi = float(both.min()), float(both.max())
    return (lo, hi) if hi > lo else (lo - 1.0, hi + 1.0)


# ---------------------------------------------------------------- stations

@dataclasses.dataclass(frozen=True)
class Station:
    code: str
    lat: float
    lon: float
    fold: int


@functools.lru_cache(maxsize=1)
def stations() -> list[Station]:
    st = _spec()["station"]["stations"]
    return [Station(c, float(s["lat"]), float(s["lon"]), int(s["fold"]))
            for c, s in sorted(st.items()) if s["admitted"]]


def station(code: str) -> Station:
    for s in stations():
        if s.code == code:
            return s
    raise ValueError(f"unknown station {code!r}")


@functools.lru_cache(maxsize=1024)
def _station_year(code: str, year: int) -> np.ndarray | None:
    """Observed (param, hour of year) for one station-year, as the dataset
    builds it (data.load_labels, then data.screen), or None without a file.
    Test years are not blanked: the viewer shows them, nothing trains on them."""
    path = os.path.join(paths["labels"], f"{code}_{year}.parquet")
    if not os.path.exists(path):
        return None
    obs = data.load_labels([path], year)
    hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    if data.screen(hours, obs, np.array([station(code).lon])):
        obs[:] = np.nan
    return obs[:, :, 0]


def observed(code: str, period: Period) -> pd.DataFrame:
    """Observed foF2 and hmF2 at a station, every hour of the period."""
    hours = period.hours
    out = pd.DataFrame(np.nan, index=hours, columns=[f"{p}_obs" for p in PARAMS])
    for year in np.unique(hours.year):
        obs = _station_year(code, int(year))
        if obs is None:
            continue
        rows = hours.year == year
        pos = ((hours[rows] - pd.Timestamp(int(year), 1, 1)) / pd.Timedelta(hours=1)).astype(int)
        for i, p in enumerate(PARAMS):
            out.loc[rows, f"{p}_obs"] = obs[i, pos]
    return out


@functools.lru_cache(maxsize=64)
def _stations_with_obs(start, end, param) -> tuple[str, ...]:
    period = Period(start, end, "")
    return tuple(s.code for s in stations()
                 if observed(s.code, period)[f"{param}_obs"].notna().any())


def stations_with_obs(period: Period, param: str) -> list[str]:
    return list(_stations_with_obs(period.start, period.end, param))


def station_series(code: str, period: Period, model_name: str = "seen") -> pd.DataFrame:
    """Observed, PyIRI and corrected at one station, every hour of the period.

    model_name "seen" is the released ensemble; "unseen" is the fold ensemble
    trained without this station."""
    s = station(code)
    if model_name == "seen":
        ens = _ensemble("seen")
    elif model_name == "unseen":
        ens = _ensemble(f"fold{s.fold}")
    else:
        raise ValueError("model_name must be 'seen' or 'unseen'")
    pred = model.predict(ens, period.hours, [s.lat], [s.lon], drivers())
    obs = observed(code, period).reset_index(drop=True)
    cols = ["time", "foF2_obs", "hmF2_obs", "foF2_pyiri", "foF2", "hmF2_pyiri", "hmF2",
            "hmF2_corrected"]
    return pd.concat([pred, obs], axis=1)[cols]


def station_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Per parameter: hours with an observation and both predictions, RMSE
    of PyIRI and the model, the share of PyIRI's mean squared error removed
    and the bias (observed minus predicted). NaN where there are none."""
    rows = {}
    for p in PARAMS:
        obs, base, mod = (df[c].to_numpy(float) for c in (f"{p}_obs", f"{p}_pyiri", p))
        ok = np.isfinite(obs) & np.isfinite(base) & np.isfinite(mod)
        n = int(ok.sum())
        if n == 0:
            rows[p] = dict(n=0, rmse_pyiri=np.nan, rmse_model=np.nan,
                           error_removed=np.nan, bias_pyiri=np.nan, bias_model=np.nan)
            continue
        eb, em = obs[ok] - base[ok], obs[ok] - mod[ok]
        mse_b, mse_m = np.mean(eb ** 2), np.mean(em ** 2)
        rows[p] = dict(n=n, rmse_pyiri=np.sqrt(mse_b), rmse_model=np.sqrt(mse_m),
                       error_removed=1 - mse_m / mse_b if mse_b > 0 else np.nan,
                       bias_pyiri=eb.mean(), bias_model=em.mean())
    return pd.DataFrame.from_dict(rows, orient="index")[
        ["n", "rmse_pyiri", "rmse_model", "error_removed", "bias_pyiri", "bias_model"]]


# ---------------------------------------------------------------- drivers

def driver_series(period: Period, pad_hours: int = 0) -> pd.DataFrame:
    """The indices behind each hour, as the model reads them: f107 is the
    daily F10.7 the model uses that hour (the day's value from 21 UT,
    the previous day's before), f107_81 its trailing 81-day mean; kp, dst
    and ae are the hourly indices. ``pad_hours`` adds hours before the
    period, never before the first hour the model can predict."""
    first, _ = driver_range()
    start = max(period.start - pd.Timedelta(hours=pad_hours), first)
    hours = pd.date_range(start, period.end, freq="h")
    X, groups = model.features(drivers(), hours)
    g = list(groups)
    raw = drivers().reindex(hours)
    out = pd.DataFrame({"f107": X[:, g.index("f107")], "f107_81": X[:, g.index("f107_81")],
                        "kp": raw.kp.to_numpy(), "dst": raw.dst.to_numpy(),
                        "ae": raw.ae.to_numpy()}, index=hours)
    out.index.name = "time"
    return out


def hour_summary(hour) -> dict:
    """Indices at one hour and whether its hmF2 is corrected."""
    hour = pd.Timestamp(hour)
    row = driver_series(Period(hour, hour, "")).iloc[0]
    X, _ = model.features(drivers(), pd.DatetimeIndex([hour]))
    # as model.predict: hmF2 is corrected when every input is present, the
    # day's own F10.7 lets PyIRI run, and the 81-day mean is within the limit
    day_f107 = drivers().f107.resample("1D").first().get(hour.floor("D"), np.nan)
    ok = (bool(np.isfinite(X).all()) and bool(np.isfinite(day_f107))
          and bool(row.f107_81 <= HMF2_LIMIT))
    return {k: float(row[k]) for k in ("kp", "dst", "ae", "f107", "f107_81")} | {
        "hmf2_corrected": ok}
