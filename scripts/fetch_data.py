"""Rebuild the dataset from its public sources instead of downloading the
snapshot: the space-weather indices from NASA OMNI2 (seconds) and the
ionosonde labels from the NOAA mirror of GIRO (several hours; NOAA
throttles bursts, so one station at a time). Finished station-years are
skipped, so it is safe to stop and rerun.

    python scripts/fetch_data.py

The archive is still being updated, so a rebuild may differ slightly from
the snapshot the model was trained on; scripts/baselines.py reports
whether the data match. Needs curl on the PATH (macOS, Linux and
Windows 10 or later ship it).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRIES, PAUSE = 3, 300            # per station; seconds, growing with each try


def run(*args: str) -> bool:
    path = [os.path.join(ROOT, "src"), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in path if p)}
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=env).returncode == 0


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)        # progress shows in a log file
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from iricoeff import splits

    os.makedirs(os.path.join(ROOT, "data", "labels"), exist_ok=True)
    if not run("iricoeff.fetch_drivers", "--years", "1999-2024",
               "--out", os.path.join("data", "drivers.parquet")):
        sys.exit("fetching the indices failed")
    st = splits.load(os.path.join(ROOT, "splits", "v4.json"))["station"]["stations"]
    for code in sorted(c for c, s in st.items() if s["admitted"]):
        for attempt in range(1, TRIES + 1):
            if run("iricoeff.fetch_ionosonde", "--stations", code, "--parallel", "4",
                   "--out", os.path.join("data", "labels")):
                break
            print(f"{code}: try {attempt} failed, pausing", flush=True)
            time.sleep(PAUSE * attempt)
    print("done: data/labels and data/drivers.parquet")


if __name__ == "__main__":
    main()
