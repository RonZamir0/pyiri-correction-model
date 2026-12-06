"""The split rules: storms are never cut, and no training hour sits near a held-out one."""
import os

import numpy as np
import pandas as pd

from iricoeff import splits as sp

HOURS = pd.date_range("2013-12-01", "2014-02-28 23:00", freq="h")
SPEC = {
    "gap_hours": 72,
    "storm_window_hours": [-24, 72],
    "year": {"val": [], "test": [2014]},
    "storms": [
        # peak in 2013, window runs into 2014: the whole window stays train
        {"t_min": "2013-12-31T20:00:00", "split": "test"},
        {"t_min": "2014-02-10T00:00:00", "split": "test"},
    ],
}


def test_year_split_keeps_storm_whole():
    lab = sp.time_labels(SPEC, "year", HOURS)
    window = (HOURS >= "2013-12-30T20:00") & (HOURS <= "2014-01-03T20:00")
    assert set(lab[window]) <= {"train", "gap"}
    assert lab[pd.Timestamp("2014-02-01 12:00")] == "test"


def test_gap_separates_train_from_held_out():
    for axis in ("year", "storm"):
        lab = sp.time_labels(SPEC, axis, HOURS)
        train = lab.index[lab == "train"]
        held = lab.index[lab.isin(["val", "test"])]
        gaps = np.abs(train.values[:, None] - held.values[None, :]).min(axis=1)
        assert (gaps > np.timedelta64(72, "h")).all()


def test_release_split_years():
    spec = sp.load(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "splits", "v4.json"))
    assert spec["year"] == {"val": [2014, 2017], "test": [2023, 2024]}
    admitted = [c for c, s in spec["station"]["stations"].items() if s["admitted"]]
    assert len(admitted) == 103
    assert sorted(c for f in spec["station"]["folds"] for c in f) == sorted(admitted)
