"""Train, validation and test labels for every hour, from a frozen split file.

``splits/v4.json`` holds the years (validation 2014 and 2017, test 2023 and
2024, the rest train), the geomagnetic storms (Kp 5 or more, each with its
peak hour), and five groups of stations ("folds") used to score stations a
network never saw. Data are never split at random: hourly ionospheric data
are strongly autocorrelated, and a random split would invent skill.

Two rules hold on every time axis:

* A storm is never cut. Its window, 24 h before the peak to 72 h after,
  takes the label of the hour of its peak.
* Training hours within ``gap_hours`` (72) of a validation or test hour
  become ``gap`` and are dropped, so no input window straddles the split.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

TRAIN, VAL, TEST, GAP = "train", "val", "test", "gap"


def _storm_windows(spec: dict):
    before, after = spec["storm_window_hours"]
    for s in spec["storms"]:
        t = pd.Timestamp(s["t_min"])
        yield s, t + pd.Timedelta(hours=before), t + pd.Timedelta(hours=after)


def _apply_gap(labels: pd.Series, gap_hours: int) -> pd.Series:
    held = (labels != TRAIN).to_numpy()
    if not held.any():
        return labels
    # distance in hours from each hour to the nearest held-out hour
    hours = ((labels.index - labels.index[0]) / pd.Timedelta(hours=1)).to_numpy()
    held_h = hours[held]
    pos = np.searchsorted(held_h, hours)
    left = np.abs(hours - held_h[np.clip(pos - 1, 0, held_h.size - 1)])
    right = np.abs(held_h[np.clip(pos, 0, held_h.size - 1)] - hours)
    near = np.minimum(left, right) <= gap_hours
    out = labels.copy()
    out[(labels == TRAIN).to_numpy() & near] = GAP
    return out


def time_labels(spec: dict, axis: str, index: pd.DatetimeIndex) -> pd.Series:
    """Label each hour train, val, test or gap.

    ``axis`` "year" holds out whole years (the split the model uses);
    "storm" holds out the storms marked val or test in the split file.
    """
    labels = pd.Series(TRAIN, index=index)
    if axis == "year":
        for label in (VAL, TEST):
            labels[index.year.isin(spec["year"][label])] = label
        for s, start, end in _storm_windows(spec):
            year = pd.Timestamp(s["t_min"]).year
            label = (TEST if year in spec["year"][TEST]
                     else VAL if year in spec["year"][VAL] else TRAIN)
            labels[(index >= start) & (index <= end)] = label
    elif axis == "storm":
        for s, start, end in _storm_windows(spec):
            labels[(index >= start) & (index <= end)] = s["split"]
    else:
        raise ValueError(f"axis must be 'year' or 'storm', got {axis!r}")
    return _apply_gap(labels, spec["gap_hours"])


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
