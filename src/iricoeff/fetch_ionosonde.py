"""Download ionosonde characteristics (foF2, hmF2, ...) from the NOAA mirror.

One file per station-day holds every sounding of that day (about 94 KB).
Each station-year is written to ``<out>/<code>_<year>.parquet`` with one
row per sounding, and station-years already present are skipped, so an
interrupted run can simply be restarted.

Station positions and years come from the split file, so with no
``--stations`` this fetches every station the model uses, over the years
the archive holds for it:

    python -m iricoeff.fetch_ionosonde --out data/labels
    python -m iricoeff.fetch_ionosonde --stations BC840 --years 2015 --days 70-80 \
        --out runs/fetch_smoke                 # a quick test first

NOAA throttles bursts with HTTP 429; downloads are retried with growing
pauses. Fetching one station at a time with ``--parallel 4`` is gentlest.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import tempfile

import pandas as pd

from .sources import DAT_MISSING, NOAA, get_many, list_links

# Only these are ever useful as labels; the other columns of the .dat files
# are ionogram diagnostics.
KEEP = ["foF2", "hmF2", "foF1", "hmF1", "foE", "foEs", "TEC"]
SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "splits", "v4.json")


def days_present(ursi: str, year: int) -> list[str]:
    """Day-of-year directories the mirror actually has; coverage is patchy."""
    return [d.strip("/") for d in
            list_links(f"{NOAA}/{ursi}/{year}/daily/", r'href="(\d{3}/)"')]


def parse_dat(text: str, ursi: str) -> pd.DataFrame:
    """Parse one station-day .dat file.

    Two traps live in this format:

    1. Every record is preceded by its own two-line header, and most records
       appear twice: a day with 288 soundings parses to about 301 rows, of
       which 288 are unique. Deduplicate on timestamp.
    2. A parameter the autoscaler did not measure is written as 0.000, not
       as a sentinel such as 9999, so 0.000 is read as missing.

    The column set varies by station, so the header is re-read rather than
    assumed.
    """
    names: list[str] = []
    rows = []
    for line in text.splitlines():
        if line.startswith("#"):
            if "UT_Time" in line:
                names = line.replace("#", "").split()[1:]
            continue
        parts = line.split()
        if len(parts) < 4 or not names:
            continue
        try:
            yr, doy, hms = int(parts[0]), int(parts[1]), parts[2]
            vals = [float(v) for v in parts[3:]]
        except ValueError:
            continue
        h, m, s = (int(float(x)) for x in hms.split(":"))
        when = (dt.datetime(yr, 1, 1) + dt.timedelta(days=doy - 1, hours=h,
                                                     minutes=m, seconds=s))
        rows.append({"datetime": when, **dict(zip(names, vals))})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates(subset="datetime")
    df.insert(0, "ursi", ursi)
    for c in df.columns:
        if c in KEEP:
            df[c] = df[c].mask(df[c] == DAT_MISSING)
    cols = ["ursi", "datetime"] + [c for c in KEEP if c in df.columns]
    return df[cols].sort_values("datetime").reset_index(drop=True)


def fetch_year(ursi: str, year: int, parallel: int = 16,
               doys: range | None = None) -> pd.DataFrame:
    days = days_present(ursi, year)
    if doys is not None:
        days = [d for d in days if int(d) in doys]
    if not days:
        return pd.DataFrame()
    with tempfile.TemporaryDirectory() as tmp:
        jobs = {f"{NOAA}/{ursi}/{year}/daily/{d}/misc/{ursi}_{year}{d}.dat":
                os.path.join(tmp, f"{d}.dat") for d in days}
        ok = get_many(jobs, parallel=parallel)
        frames = []
        for u, good in ok.items():
            if good:
                with open(jobs[u], encoding="utf-8", errors="replace") as fh:
                    frames.append(parse_dat(fh.read(), ursi))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--stations", nargs="*",
                    help="station codes (default: every station the split admits)")
    ap.add_argument("--years", help="2015 or 2010-2024 (default: each station's "
                                    "years in the split file, within 2010 to 2024)")
    ap.add_argument("--splits", default=SPLITS)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--days", help="limit to a day-of-year range, e.g. 70-80, for a "
                                   "smoke test")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)        # progress shows in a log file
    doys = None
    if args.days:
        d0, _, d1 = args.days.partition("-")
        doys = range(int(d0), int(d1 or d0) + 1)
    with open(args.splits, encoding="utf-8") as fh:
        spec = json.load(fh)
    st = spec["station"]["stations"]
    y0, y1 = spec["years"]
    codes = args.stations or sorted(c for c, s in st.items() if s["admitted"])
    os.makedirs(args.out, exist_ok=True)

    for ursi in codes:
        if args.years:
            lo, _, hi = args.years.partition("-")
            years = range(int(lo), int(hi or lo) + 1)
        else:
            years = [y for y in st[ursi]["years"] if y0 <= y <= y1]
        for year in years:
            dest = os.path.join(args.out, f"{ursi}_{year}.parquet")
            if os.path.exists(dest):
                print(f"{ursi} {year}: present")
                continue
            df = fetch_year(ursi, year, args.parallel, doys)
            if df.empty:
                print(f"{ursi} {year}: no data")
                continue
            df["lat"] = st.get(ursi, {}).get("lat")
            df["lon"] = st.get(ursi, {}).get("lon")
            df.to_parquet(dest, index=False)
            print(f"{ursi} {year}: {len(df):>6} records -> {dest}")


if __name__ == "__main__":
    main()
