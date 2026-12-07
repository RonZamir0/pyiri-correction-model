"""Download the space-weather indices from NASA's OMNI2 hourly files.

One fixed-width file per year (about 2.8 MB) carries every index at hourly
cadence, so a solar cycle is about a dozen requests and takes seconds:

    python -m iricoeff.fetch_drivers --years 2000-2024 --out data/drivers.parquet

Columns: datetime, f107 (daily solar flux at 10.7 cm, in sfu, adjusted to
1 AU, repeated over the day's 24 hours), f107_81 (its centred 81-day mean,
kept for reference only), kp, ap, dst (nT) and ae (nT). The model never uses
the centred mean, which would need future data; it computes a trailing
81-day mean from the daily values instead. Fetch from at least 120 days
before the first hour you will predict.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import os

import numpy as np
import pandas as pd

from .sources import OMNI, get

# 1-indexed column positions in omni2_YYYY.dat, per the SPDF format document.
# The file has no header, and unused slots are filled with 9s of varying width,
# which is why each variable needs its own sentinel.
COLS = {
    "year": (1, None), "doy": (2, None), "hour": (3, None),
    "kp10": (39, 99),       # Kp x 10, integer
    "dst": (41, 99999),     # nT
    "ae": (42, 9999),       # nT
    "f107": (51, 999.9),    # solar flux units
    "ap": (50, 999),
}
# SymH is not in OMNI2 hourly -- it exists only in the 1-min OMNI product. Dst
# above is the hourly equivalent; do not add a symh column that is a copy of it.


def _read_year(year: int) -> pd.DataFrame:
    raw = get(OMNI.format(year=year)).decode()
    arr = np.loadtxt(io.StringIO(raw))
    out = {}
    for name, (pos, fill) in COLS.items():
        v = arr[:, pos - 1].astype(float)
        if fill is not None:
            v = np.where(v >= fill, np.nan, v)
        out[name] = v
    df = pd.DataFrame(out)
    df["kp"] = df.pop("kp10") / 10.0
    df["datetime"] = [dt.datetime(int(y), 1, 1)
                      + dt.timedelta(days=int(d) - 1, hours=int(h))
                      for y, d, h in zip(df.year, df.doy, df.hour)]
    return df.drop(columns=["year", "doy", "hour"])


def fetch(years: range) -> pd.DataFrame:
    df = pd.concat([_read_year(y) for y in years], ignore_index=True)
    df = df.sort_values("datetime").reset_index(drop=True)

    # 81-day centred mean of the DAILY F10.7, then broadcast back to hourly.
    daily = (df.set_index("datetime")["f107"].resample("1D").mean())
    df["f107_81"] = (daily.rolling(81, center=True, min_periods=81).mean()
                     .reindex(df["datetime"].dt.floor("D")).to_numpy())

    cols = ["datetime", "f107", "f107_81", "kp", "ap", "dst", "ae"]
    return df[cols]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", required=True, help="2015 or 2010-2020")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lo, _, hi = args.years.partition("-")
    df = fetch(range(int(lo), int(hi or lo) + 1))
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"{len(df)} hourly records -> {args.out}")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()
