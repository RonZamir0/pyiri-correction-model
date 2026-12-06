"""Baselines a network must beat: PyIRI plus a fitted constant offset.

Fitted on training hours from PyIRI's error (observed minus PyIRI):

    pyiri               PyIRI as shipped, no offset
    global_offset       one offset for every station and hour
    station_offset      one offset per station
    station_lt_offset   one offset per station and local-time hour

The station offsets need a station's own training data, so they exist
only at stations that trained; at a new site the comparison is PyIRI and
the global offset. A station with under 100 training hours falls back to
the global offset, and a local-time bin with under 20 to its station's.
"""
from __future__ import annotations

import numpy as np

BASELINES = ("pyiri", "global_offset", "station_offset", "station_lt_offset")
MIN_STATION_FIT, MIN_BIN_FIT = 100, 20


def fit_offsets(R: np.ndarray, fit: np.ndarray, lt: np.ndarray):
    """Offsets from errors R (hour, station) where ``fit`` holds.

    Returns the global offset, the per-station offsets (station,), the
    per-station local-time offsets (24, station), and how many fell back.
    """
    m = fit & np.isfinite(R)
    Rz = np.where(m, R, 0.0)
    g1 = Rz.sum() / m.sum()
    n_s = m.sum(0)
    o2 = np.where(n_s >= MIN_STATION_FIT, Rz.sum(0) / np.maximum(n_s, 1), g1)
    o3 = np.tile(o2, (24, 1))
    for b in range(24):
        mb = m & (lt == b)
        nb = mb.sum(0)
        o3[b] = np.where(nb >= MIN_BIN_FIT, np.where(mb, R, 0.0).sum(0)
                         / np.maximum(nb, 1), o2)
    fell = {"station_offset": int((n_s < MIN_STATION_FIT).sum()),
            "station_lt_offset": int(sum(((m & (lt == b)).sum(0) < MIN_BIN_FIT).sum()
                                         for b in range(24)))}
    return g1, o2, o3, fell


def offset(name: str, g1, o2, o3, lt):
    """The offset of baseline ``name`` at every (hour, station) of ``lt``."""
    S = lt.shape[1]
    return {"pyiri": lambda: np.zeros(lt.shape),
            "global_offset": lambda: np.full(lt.shape, g1),
            "station_offset": lambda: np.broadcast_to(o2, lt.shape),
            "station_lt_offset": lambda: o3[lt, np.arange(S)]}[name]()


def sse_n(err: np.ndarray, score: np.ndarray):
    """Per station: sum of squared error, count and sum of error where
    ``score`` holds and the error is finite."""
    m = score & np.isfinite(err)
    return np.where(m, err ** 2, 0.0).sum(0), m.sum(0), np.where(m, err, 0.0).sum(0)


def per_station_rmse(err, score):
    """Per station: RMSE, number of hours and mean error (bias)."""
    sse, n, bias = sse_n(err, score)
    return np.sqrt(sse / np.maximum(n, 1)), n, bias / np.maximum(n, 1)
