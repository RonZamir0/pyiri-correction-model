"""Scoring: per-station error, summaries across stations, and the readouts.

Every score is computed per station first (RMSE over that station's hours
in the readout) and then summarized across stations by the median, so a
few stations with many hours cannot dominate. "Share removed" is the share
of PyIRI's mean squared error a model removes at a station,
1 - (RMSE_model / RMSE_pyiri)^2, and the summary reports its median over
stations. "Beats" counts the stations where one model's RMSE is lower
than another's.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import binom

ALPHA = 0.05
R_EARTH_KM = 6371.0
QUIET_KP = 5.0
STORM_PHASES = {"before": (-24, 0), "day1": (0, 24), "recovery": (24, 72)}
LOW_QD, HIGH_QD, POLAR_QD = 20.0, 60.0, 75.0
QD_EPOCHS = (2014, 2019)


def great_circle(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = (math.sin(dp / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2)
    return 2 * R_EARTH_KM * math.asin(min(1.0, math.sqrt(h)))


def k_needed(n: int) -> int:
    """Fewest stations out of n a model must win for a one-sided sign test
    at the 5% level, against the hypothesis that each station is a coin flip."""
    return next(k for k in range(n + 1) if binom.sf(k - 1, n, 0.5) < ALPHA)


def summarize(rmse: dict, bias: dict, n, min_n: int, keys) -> dict:
    """Median and mean RMSE across stations with at least ``min_n`` hours,
    the median share of PyIRI's MSE removed, the median bias, and for every
    pair of models the number of stations where one beats the other.
    ``rmse`` and ``bias`` map a model name to a per-station array and must
    include "pyiri"."""
    ok = n >= min_n
    out = {"scored": int(ok.sum())}
    if not ok.any():
        return out
    for k in keys:
        x = {"median": float(np.median(rmse[k][ok])), "mean": float(rmse[k][ok].mean()),
             "share_removed": float(np.median(1 - (rmse[k][ok] / rmse["pyiri"][ok]) ** 2)),
             "median_bias": float(np.median(bias[k][ok]))}
        for j in keys:
            if j != k:
                x[f"beats_{j}"] = int((rmse[k][ok] < rmse[j][ok]).sum())
        out[k] = x
    return out


def median_ci(per: dict, min_n: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% interval of each model's median RMSE, resampling whole events.

    ``per`` maps a model to an array (event, 2, station) of the sum of
    squared error and the number of hours in each event at each station.
    """
    n_events = next(iter(per.values())).shape[0]
    rng = np.random.default_rng(seed)
    meds = {k: [] for k in per}
    for _ in range(n_boot):
        pick = rng.integers(0, n_events, n_events)
        for k in per:
            sse_b, n_b = per[k][pick].sum(0)
            good = n_b >= min_n
            if good.any():
                meds[k].append(np.median(np.sqrt(sse_b[good] / n_b[good])))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in meds.items()}


def storm_windows(hours: pd.DatetimeIndex, peaks, before: int, after: int):
    """Mask of hours inside any storm window, and each hour's nearest
    containing storm (index into ``peaks``, -1 if none)."""
    unit = np.full(hours.size, -1)
    dist = np.full(hours.size, np.inf)
    for j, t in enumerate(peaks):
        lag = ((hours - t) / pd.Timedelta(hours=1)).to_numpy()
        inside = (lag >= before) & (lag <= after) & (np.abs(lag) < dist)
        unit[inside] = j
        dist[inside] = np.abs(lag[inside])
    return unit >= 0, unit


def qd_lat(lat, lon) -> np.ndarray:
    """Quasi-dipole latitude by PyIRI's Apex transform, averaged over QD_EPOCHS."""
    import PyIRI.sh_library as shl

    q = [shl.Apex(lat, lon, pd.Timestamp(y, 1, 1), "GEO_2_MLT")[0] for y in QD_EPOCHS]
    return np.mean(q, axis=0)


def latitude_band(qd) -> np.ndarray:
    """low under 20 degrees of quasi-dipole latitude, high from 60, else mid."""
    a = np.abs(qd)
    return np.where(a < LOW_QD, "low", np.where(a >= HIGH_QD, "high", "mid"))
