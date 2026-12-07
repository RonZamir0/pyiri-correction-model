"""Load a trained model and predict foF2 and hmF2 at any location.

The network sees space-weather inputs only (61 per hour, see ``features``)
and outputs a correction to PyIRI's spherical-harmonic coefficients.
Location enters only afterwards, through PyIRI's frozen basis
(``basis.build``), so a prediction can be made at any latitude and
longitude, with or without an ionosonde. The corrected value is PyIRI as
shipped plus the correction.

    from iricoeff import model
    ens = model.load("models/v1")
    drivers = model.read_drivers("data/drivers.parquet")
    out = model.predict(ens, pd.date_range("2024-05-11", periods=24, freq="h"),
                        lat=[40.0], lon=[-105.3], drivers=drivers)

``drivers`` is an hourly table with columns f107 (daily, sfu), kp, dst
(nT) and ae (nT), as written by ``iricoeff.fetch_drivers`` from OMNI2. It
must start at least 120 days before the first prediction time. Times are
whole UT hours. From the shell:

    python -m iricoeff.model --time 2024-05-11T00 --end 2024-05-11T23 \
        --lat 40 --lon -105.3
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

from . import basis
from .network import LMAX, N_MODES, PARAMS, standardize  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_WEIGHTS = os.path.join(ROOT, "models", "v1")
DEFAULT_DRIVERS = os.path.join(ROOT, "data", "drivers.parquet")
F107_SWITCH_UT = 21          # the day's F10.7 is used from this UT hour on
WINDOW = {"f107": 2, "f107_81": 1, "kp": 8, "dst": 24, "log1p_ae": 24, "doy": 2}
PAD_HOURS = 24 * 120


def read_drivers(path: str) -> pd.DataFrame:
    """An OMNI2 driver parquet as an hourly table indexed by datetime."""
    d = pd.read_parquet(path)
    return d.set_index("datetime") if "datetime" in d else d


def features(drivers: pd.DataFrame, hours: pd.DatetimeIndex):
    """The 61 inputs per hour, unstandardized, and their group names.

    Newest first within each group: F10.7 for the current and previous day,
    its trailing 81-day mean, the last 8 completed three-hour Kp blocks, the
    previous 24 hours each of Dst and log(1 + AE), and day of year as sine
    and cosine. Every input is known by the hour it serves, so the model
    could run in real time; it never uses a centred average.
    """
    grid = pd.date_range(drivers.index.min(), drivers.index.max(), freq="h")
    d = drivers.reindex(grid)
    pos = grid.get_indexer(hours)
    if (pos < 0).any() or pos.min() < PAD_HOURS:
        raise ValueError("drivers must cover every hour, from 120 days before the first")
    dst, ae, kp = d.dst.to_numpy(), np.log1p(d.ae.to_numpy()), d.kp.to_numpy()
    lag = np.arange(WINDOW["dst"])
    blocks = {}
    daily = d.f107.resample("1D").first()
    trail = daily.rolling(81, min_periods=60).mean()
    dstar = hours.floor("D") - pd.to_timedelta(
        (hours.hour < F107_SWITCH_UT).astype(int), unit="D")
    di = daily.index.get_indexer(dstar)
    blocks["f107"] = daily.to_numpy()[di[:, None] - np.arange(WINDOW["f107"])]
    blocks["f107_81"] = trail.to_numpy()[di][:, None]
    b0 = pos - (hours.hour.to_numpy() % 3) - 3
    blocks["kp"] = kp[b0[:, None] - 3 * np.arange(WINDOW["kp"])]
    blocks["dst"] = dst[pos[:, None] - 1 - lag]
    blocks["log1p_ae"] = ae[pos[:, None] - 1 - lag]
    doy = hours.day_of_year.to_numpy()
    blocks["doy"] = np.stack([np.sin(2 * np.pi * doy / 365.25),
                              np.cos(2 * np.pi * doy / 365.25)], 1)
    X = np.concatenate(list(blocks.values()), 1)
    groups = np.concatenate([[k] * v.shape[1] for k, v in blocks.items()])
    return X, groups


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def network_paths(folder: str, name: str = "seen") -> list[str]:
    """The ensemble ``name``: ``model_seen_seed*.pt`` in ``folder``, or
    ``model_fold<k>_seed*.pt`` in ``folder/folds`` for name ``fold<k>``."""
    where = os.path.join(folder, "folds") if name.startswith("fold") else folder
    return sorted(glob.glob(os.path.join(where, f"model_{name}_seed*.pt")),
                  key=lambda p: int(re.search(r"seed(\d+)", p).group(1)))


def load(folder: str = DEFAULT_WEIGHTS, name: str = "seen") -> dict:
    """An ensemble: its networks, input statistics and training stations.

    ``name`` is "seen" (the model trained on every station, the one to use)
    or "fold1" to "fold5" (each trained without one group of stations, used
    to score stations a network never saw). A released folder holds
    ``manifest.json``: each file's sha256 is checked against it, and its
    hmF2 fallback becomes ``predict``'s default.
    """
    import torch

    from .network import Net

    paths = network_paths(folder, name)
    if not paths:
        raise FileNotFoundError(f"no model_{name}_seed*.pt in {folder}")
    manifest = None
    if os.path.exists(os.path.join(folder, "manifest.json")):
        with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        files = {**manifest["ensemble"]["files"],
                 **manifest.get("fold_networks", {}).get("files", {})}
        # manifest keys use "/" (folds/model_...), whatever the OS
        rel = [os.path.relpath(p, folder).replace(os.sep, "/") for p in paths]
        if name == "seen" and sorted(rel) != sorted(manifest["ensemble"]["files"]):
            raise ValueError(f"{folder}: networks differ from the manifest's list")
        for p, r in zip(paths, rel):
            if r not in files or sha256(p) != files[r]:
                raise ValueError(f"{p}: sha256 differs from the manifest")
    nets, stats = [], None
    for p in paths:
        ck = torch.load(p, weights_only=False)
        net = Net(len(ck["groups"]), ck["scale"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        nets.append(net)
        if stats is not None and ck["input_stats"] != stats:
            raise ValueError(f"{p}: input statistics differ within the ensemble")
        stats, groups, codes = ck["input_stats"], ck["groups"], ck["codes"]
    return {"nets": nets, "input_stats": stats, "groups": np.array(groups),
            "codes": codes, "paths": paths, "manifest": manifest}


def coefficient_correction(ens: dict, X_raw: np.ndarray, groups) -> np.ndarray:
    """Mean coefficient correction of the ensemble, (hour, param, mode)."""
    import torch

    if list(groups) != list(ens["groups"]):
        raise ValueError("input groups differ from the ones the model trained on")
    X = torch.from_numpy(standardize(X_raw, np.asarray(groups),
                                     ens["input_stats"]).astype(np.float32))
    with torch.no_grad():
        return np.mean([net.coefficients(X).numpy() for net in ens["nets"]], 0)


def check_locations(lat: np.ndarray, lon: np.ndarray) -> None:
    """Raise ValueError unless lat and lon pair up, are finite and in range."""
    if lat.shape != lon.shape or lat.ndim != 1:
        raise ValueError(f"give one longitude per latitude ({lat.size} latitudes, "
                         f"{lon.size} longitudes)")
    if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
        raise ValueError("latitudes and longitudes must be finite numbers")
    if (np.abs(lat) > 90).any():
        raise ValueError(f"latitude {lat[np.abs(lat) > 90][0]:g} is outside -90 to 90")
    if (np.abs(lon) > 180).any():
        bad = lon[np.abs(lon) > 180][0]
        raise ValueError(f"longitude {bad:g} is outside -180 to 180; east of 180 "
                         f"write it as {(bad + 180) % 360 - 180:g}")


def predict(ens: dict, times, lat, lon, drivers: pd.DataFrame,
            hmf2_max_f107_81: float | None | str = "manifest") -> pd.DataFrame:
    """PyIRI as shipped and the corrected foF2 (MHz) and hmF2 (km).

    Every time (whole UT hours) at every location (geographic degrees, lat
    in -90..90, lon in -180..180). Hours with a missing input get NaN for
    the corrected values and keep PyIRI's; on a day whose own F10.7 is
    missing PyIRI cannot run either, so its columns are NaN too. Times with
    a time zone are converted to UT. With ``hmf2_max_f107_81`` set, hours whose
    trailing 81-day F10.7 exceeds it return PyIRI's hmF2 unchanged, since
    the hmF2 correction does not extrapolate beyond the solar flux it was
    trained on; the column ``hmF2_corrected`` is True where hmF2 holds a
    corrected value. The default, "manifest", takes the limit from a released
    folder's manifest (157 sfu for v1) and means no limit without one;
    None turns the fallback off.
    """
    if hmf2_max_f107_81 == "manifest":
        hmf2_max_f107_81 = (ens["manifest"] or {}).get("hmf2_max_f107_81")
    hours = pd.DatetimeIndex(times)
    if hours.tz is not None:
        hours = hours.tz_convert("UTC").tz_localize(None)
    if hours.size == 0:
        raise ValueError("no times given")
    if (hours != hours.floor("h")).any():
        raise ValueError("times must be whole UT hours")
    lat = np.atleast_1d(np.asarray(lat, dtype=float))
    lon = np.atleast_1d(np.asarray(lon, dtype=float))
    check_locations(lat, lon)
    X, groups = features(drivers, hours)
    valid = np.isfinite(X).all(1)
    dC = coefficient_correction(ens, X, groups)                 # (hour, param, mode)
    dC[~valid] = np.nan
    hm_ok = np.ones(hours.size, bool)
    if hmf2_max_f107_81 is not None:
        hm_ok = X[:, list(groups).index("f107_81")] <= hmf2_max_f107_81
        dC[valid & ~hm_ok, PARAMS.index("hmF2")] = 0.0
    daily_f107 = drivers.f107.resample("1D").first()

    ut = np.arange(24.0)
    ops = {}

    def op(ym):
        if ym not in ops:
            ops[ym] = basis.build(*ym, ut, lat, lon, params=PARAMS, lmax=basis.LMAX_FULL)
        return ops[ym]

    pyiri = np.full((len(PARAMS), hours.size, lat.size), np.nan)
    corr = np.full_like(pyiri, np.nan)
    for day in hours.floor("D").unique():
        rows = np.flatnonzero(hours.floor("D") == day)
        m1, m2, fr1, fr2 = basis.months_for_day(day.year, day.month, day.day)
        f107 = daily_f107.get(day, np.nan)
        if np.isfinite(f107):
            p = basis.predict_day(op(m1), op(m2), fr1, fr2, f107)   # (param, 24, loc)
            pyiri[:, rows] = p[:, hours.hour[rows]]
        F = op((day.year, day.month)).F_SH[:N_MODES]                 # (mode, 24, loc)
        Fh = F[:, hours.hour[rows]]                                  # (mode, row, loc)
        corr[:, rows] = np.einsum("rpk,krs->prs", dC[rows], Fh)
    out = []
    for j in range(lat.size):
        df = pd.DataFrame({"time": hours, "lat": lat[j], "lon": lon[j]})
        for i, p in enumerate(PARAMS):
            df[f"{p}_pyiri"] = pyiri[i, :, j]
            df[p] = pyiri[i, :, j] + corr[i, :, j]
        df["hmF2_corrected"] = hm_ok & np.isfinite(df["hmF2"].to_numpy())
        out.append(df)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="PyIRI as shipped and the corrected foF2 and hmF2, hourly, at "
                    "given locations, from archived OMNI2 indices.")
    ap.add_argument("--time", required=True, help="first UT hour, e.g. 2024-05-11T00")
    ap.add_argument("--end", help="last UT hour, inclusive (default: --time only)")
    ap.add_argument("--lat", type=float, nargs="+", required=True, help="geographic degrees")
    ap.add_argument("--lon", type=float, nargs="+", required=True,
                    help="geographic degrees east, -180 to 180, one per --lat")
    ap.add_argument("--drivers", default=DEFAULT_DRIVERS,
                    help="OMNI2 parquet from iricoeff.fetch_drivers, from 120 days "
                         "before --time")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, help="a model folder")
    ap.add_argument("--no-hmf2-fallback", action="store_true",
                    help="correct hmF2 at every flux level (unreliable above a "
                         "trailing 81-day F10.7 of 157 sfu)")
    ap.add_argument("--csv", help="write the table here instead of printing it")
    args = ap.parse_args()
    if len(args.lat) != len(args.lon):
        ap.error("give one --lon per --lat")
    try:
        start, end = (pd.Timestamp(t) for t in (args.time, args.end or args.time))
    except ValueError as e:
        ap.error(f"cannot read the time: {e}")
    if end < start:
        ap.error(f"--end {args.end} is before --time {args.time}")
    times = pd.date_range(start, end, freq="h")
    if not os.path.exists(args.drivers):
        ap.exit(1, f"{ap.prog}: error: no driver file {args.drivers}; download the "
                   "indices with python -m iricoeff.fetch_drivers (README.md, "
                   "'Get the data')\n")
    try:
        check_locations(np.asarray(args.lat), np.asarray(args.lon))
        ens = load(args.weights)
        out = predict(ens, times, args.lat, args.lon, read_drivers(args.drivers),
                      hmf2_max_f107_81=None if args.no_hmf2_fallback else "manifest")
    except (ValueError, OSError) as e:
        ap.exit(1, f"{ap.prog}: error: {e}\n")
    version = (ens["manifest"] or {}).get("model_version", args.weights)
    if args.csv:
        if os.path.dirname(args.csv):
            os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        out.to_csv(args.csv, index=False, lineterminator="\n")
        print(f"wrote {len(out)} rows to {args.csv} (model {version})")
        return
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(f"model {version}; foF2 in MHz, hmF2 in km; *_pyiri is PyIRI 0.1.7 "
              f"as shipped")
        print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
