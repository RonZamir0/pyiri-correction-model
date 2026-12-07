"""Score PyIRI and the offset baselines on the validation years.

Fits each baseline (see ``iricoeff.baselines``) on the training years and
scores it per station on the validation years 2014 and 2017: over all
validation hours, per year, and in storm windows. Then, for stations no
model trained on, the global offset fitted without each group of stations
is scored on that group. Test-year labels are never read.

    python scripts/baselines.py                  # writes runs/baselines/

The validation medians it prints are also the data check that train.py
and evaluate.py run first: on the released dataset they are PyIRI 1.125 MHz
and 32.518 km, the station offset 1.077 MHz and 31.729 km.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from iricoeff import baselines as bl                     # noqa: E402
from iricoeff import data                                # noqa: E402
from iricoeff import scoring as sc                       # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.network import PARAMS                      # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

MIN_N = 100
UNITS = {"foF2": "MHz", "hmF2": "km"}
EXPECTED = {"foF2": {"pyiri": 1.125, "station_offset": 1.077},
            "hmF2": {"pyiri": 32.518, "station_offset": 31.729}}


def check_data(R, lt, fit, val, log=print) -> bool:
    """The validation medians of PyIRI and the station offset, against the
    released dataset's values. A mismatch means the data differ."""
    ok = True
    for i, p in enumerate(PARAMS):
        g1, o2, o3, _ = bl.fit_offsets(R[i], fit, lt)
        for name, want in EXPECTED[p].items():
            r, n, _ = bl.per_station_rmse(R[i] - bl.offset(name, g1, o2, o3, lt), val)
            med = round(float(np.median(r[n >= MIN_N])), 3)
            ok &= med == want
            log(f"check data, {name} {p} validation median {med:.3f} against "
                f"{want:.3f} -> {'match' if med == want else 'MISMATCH'}")
    return ok


def score(R, lt, fit, mask, names=bl.BASELINES):
    """Per-station RMSE, n, bias and SSE of each baseline fitted on ``fit``
    and scored on ``mask``."""
    g1, o2, o3, fell = bl.fit_offsets(R, fit, lt)
    out = {}
    for k in names:
        sse, n, bias = bl.sse_n(R - bl.offset(k, g1, o2, o3, lt), mask)
        out[k] = (np.sqrt(sse / np.maximum(n, 1)), n, bias / np.maximum(n, 1), sse)
    return out, fell


def print_summary(title, s, keys, unit, ci=None):
    print(f"{title}: {s['scored']} stations scored")
    for k in keys:
        x = s[k]
        extra = f", median 95% {ci[k][0]:.3f} to {ci[k][1]:.3f}" if ci else ""
        print(f"  {k:>17}: median {x['median']:.3f} {unit}, mean {x['mean']:.3f}, "
              f"share of PyIRI's MSE removed {x['share_removed']:+.3f}, "
              f"beats PyIRI at {x.get('beats_pyiri', 0)} of {s['scored']}{extra}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "baselines"))
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)        # progress shows in a log file
    os.makedirs(args.out, exist_ok=True)

    hours, obs, pyiri, _, codes, lat, lon, spec = data.load(lock_test=True)
    test_years = hours.year.isin(spec["year"][sp.TEST])
    assert not np.isfinite(obs[:, test_years]).any(), "a test-year label is readable"
    R = (obs - pyiri).astype(np.float64)
    del obs
    print(f"stations {len(codes)}, hours {hours.size}, days without PyIRI "
          f"{int((~np.isfinite(pyiri).all((0, 2))).sum()) // 24}; test-year labels "
          f"blanked: {int(test_years.sum())} hours")

    lab = sp.time_labels(spec, "year", hours).to_numpy()
    lt = data.local_time(hours, lon)
    fit = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
    val = lab == sp.VAL
    check_data(R, lt, fit, np.broadcast_to(val[:, None], lt.shape))

    events = [s for s in spec["storms"] if s["split"] == sp.VAL]
    lo, hi = spec["storm_window_hours"]
    event_of = np.full(hours.size, -1)
    for j, s in enumerate(events):
        t = pd.Timestamp(s["t_min"])
        event_of[(hours >= t + pd.Timedelta(hours=lo)) & (hours <= t + pd.Timedelta(hours=hi))
                 & val] = j
    readouts = {"all": val, **{str(y): val & (hours.year == y)
                               for y in spec["year"][sp.VAL]},
                "storms": event_of >= 0}

    rows, summary = [], {p: {} for p in PARAMS}
    for i, p in enumerate(PARAMS):
        for name, mask in readouts.items():
            res, fell = score(R[i], lt, fit, np.broadcast_to(mask[:, None], lt.shape))
            s = sc.summarize({k: v[0] for k, v in res.items()},
                             {k: v[2] for k, v in res.items()}, res["pyiri"][1],
                             MIN_N, bl.BASELINES)
            s["fallbacks"] = fell
            ci = None
            if name == "storms":
                g1, o2, o3, _ = bl.fit_offsets(R[i], fit, lt)
                per = {k: np.stack([bl.sse_n(R[i] - bl.offset(k, g1, o2, o3, lt),
                                             np.broadcast_to((event_of == j)[:, None],
                                                             lt.shape))[:2]
                                    for j in range(len(events))])
                       for k in bl.BASELINES}
                ci = s["median_ci"] = sc.median_ci(per, MIN_N)
            summary[p][name] = s
            print_summary(f"validation {name} {p}", s, bl.BASELINES, UNITS[p], ci)
            for k in bl.BASELINES:
                for c in range(len(codes)):
                    nc = int(res[k][1][c])
                    rows.append({"readout": name, "station": codes[c], "param": p,
                                 "model": k, "n": nc,
                                 "rmse": float(res[k][0][c]) if nc else np.nan,
                                 "bias": float(res[k][2][c]) if nc else np.nan,
                                 "nearest_train_km": np.nan})

    # stations no model trained on: the global offset without each group
    score_all = np.broadcast_to(val[:, None], lt.shape)
    new_keys = ("pyiri", "global_offset")
    for i, p in enumerate(PARAMS):
        rmse = {k: np.full(len(codes), np.nan) for k in new_keys}
        bias = {k: np.full(len(codes), np.nan) for k in new_keys}
        n_all = np.zeros(len(codes), dtype=int)
        for fold in spec["station"]["folds"]:
            held = np.array([c in fold for c in codes])
            res, _ = score(R[i], lt, fit & ~held[None, :], score_all & held[None, :],
                           names=new_keys)
            for c in np.flatnonzero(held):
                d = min(sc.great_circle(lat[c], lon[c], lat[t], lon[t])
                        for t in np.flatnonzero(~held))
                n_all[c] = res["pyiri"][1][c]
                for k in new_keys:
                    rmse[k][c], bias[k][c] = res[k][0][c], res[k][2][c]
                    rows.append({"readout": "new site", "station": codes[c], "param": p,
                                 "model": k, "n": int(n_all[c]),
                                 "rmse": float(res[k][0][c]) if n_all[c] else np.nan,
                                 "bias": float(res[k][2][c]) if n_all[c] else np.nan,
                                 "nearest_train_km": d})
        s = sc.summarize(rmse, bias, n_all, MIN_N, new_keys)
        summary[p]["new site"] = s
        print_summary(f"validation, stations held out of the fit, {p}", s, new_keys,
                      UNITS[p])

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False,
                              lineterminator="\n")
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump({"split": "validation", "summary": summary}, fh, indent=1, default=str)
    print(f"wrote {args.out}/per_station.csv and summary.json")


if __name__ == "__main__":
    main()
