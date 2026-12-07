"""Score a model against PyIRI and the offset baselines, per station.

Scores the model (the mean of its seen networks) and, at every station, the
station-group network that never saw that station ("new site"), on the
validation years (default) or the test years. Readouts: all hours, each
year, quiet hours, storm windows and their phases, the largest storm,
solar flux bands, day and night, latitude bands, the polar cap, and new
sites by distance to the nearest training station.

    python scripts/evaluate.py                         # validation, models/v1
    python scripts/evaluate.py --models runs/train     # a model you trained
    python scripts/evaluate.py --split test            # the locked test years

The test years 2023 and 2024 were held out of every choice made in building
the model, and the released model was scored on them once
(results/test/). Score the test years only to reproduce that scorecard or
to score a finished model, never to choose between models: once a choice
uses them they no longer measure anything.

Writes <out>/summary.json and <out>/per_station.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from baselines import check_data                          # noqa: E402
from iricoeff import baselines as bl                     # noqa: E402
from iricoeff import data, model                         # noqa: E402
from iricoeff import network as nw                       # noqa: E402
from iricoeff import scoring as sc                       # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.network import PARAMS                      # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

MIN_N, MIN_N_STORM = 100, 50
F107_EDGES = (150.0, 200.0)
DIST_EDGES = (500.0, 1500.0)
UNITS = {"foF2": "MHz", "hmF2": "km"}
GROUPS = {"seen": ("pyiri", "station_offset", "station_lt_offset", "model"),
          "new site": ("pyiri", "global_offset", "model_new_site")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=os.path.join(ROOT, "models", "v1"),
                    help="folder with model_seen_seed*.pt and folds/")
    ap.add_argument("--split", choices=("validation", "test"), default="validation")
    ap.add_argument("--out", help="default runs/evaluate_<split>")
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, "runs", f"evaluate_{args.split}")
    n_folds = len(sp.load(data.SPLITS)["station"]["folds"])
    missing = [n for n in ["seen"] + [f"fold{k}" for k in range(1, n_folds + 1)]
               if not model.network_paths(args.models, n)]
    if missing:
        sys.exit(f"{args.models} has no networks for {', '.join(missing)}: evaluating "
                 "needs the model and every station group's networks, as a full run "
                 "of scripts/train.py writes them (a --smoke run trains group 1 only)")
    os.makedirs(out, exist_ok=True)
    log = lambda s: print(s, flush=True)                            # noqa: E731
    target = sp.TEST if args.split == "test" else sp.VAL

    hours, obs, pyiri, fsh, codes, lat, lon, spec = data.load(
        lock_test=target != sp.TEST, log=log)
    R = (obs - pyiri).astype(np.float64)
    del obs
    lab = sp.time_labels(spec, "year", hours).to_numpy()
    lt = data.local_time(hours, lon)
    fit_all = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
    ok = check_data(R, lt, fit_all, np.broadcast_to((lab == sp.VAL)[:, None], lt.shape),
                    log)

    seen = model.load(args.models, "seen")
    if seen["codes"] != codes:
        sys.exit("the model trained on other stations than splits/v4.json admits")
    X_raw, groups = data.inputs(hours)
    valid = np.isfinite(X_raw).all(1) & np.isfinite(pyiri).all((0, 2))
    tr0 = valid & (lab == sp.TRAIN) & np.isfinite(R).any((0, 2))
    stats = nw.fit_standardization(X_raw, groups, np.flatnonzero(tr0))
    saved = seen["input_stats"]
    # equal up to rounding: numpy versions differ in the last bit of a mean
    same = set(stats) == set(saved) and all(
        np.allclose(stats[k], saved[k], rtol=1e-9, atol=0) for k in stats)
    ok &= same
    log(f"check input statistics against the model's saved ones -> "
        f"{'match' if same else 'MISMATCH'}")
    if not ok:
        sys.exit("check failed: the data differ from the released dataset")
    X = nw.standardize(X_raw, groups, saved)

    Xt = torch.from_numpy(X.astype(np.float32))
    Ft = torch.from_numpy(np.array(fsh))
    m_idx = torch.from_numpy(((hours.year - hours.year[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731
    ens = lambda nets, rows: np.mean(                                # noqa: E731
        [nw.correction(n, Xt, F_of, rows) for n in nets], 0)

    rows = np.flatnonzero(valid & (lab == target))
    log(f"scoring the {args.split} years {spec['year'][target]}; {rows.size} hours")
    c_seen = ens(seen["nets"], rows)
    fold_of = np.full(len(codes), -1)
    for f, fold in enumerate(spec["station"]["folds"]):
        for c in fold:
            fold_of[codes.index(c)] = f
    c_new = np.full_like(c_seen, np.nan)
    dist = np.zeros(len(codes))
    for f in range(len(spec["station"]["folds"])):
        held = fold_of == f
        c_new[:, :, held] = ens(model.load(args.models, f"fold{f + 1}")["nets"],
                                rows)[:, :, held]
        for c in np.flatnonzero(held):
            dist[c] = min(sc.great_circle(lat[c], lon[c], lat[t], lon[t])
                          for t in np.flatnonzero(~held))

    # readout masks, (row, station)
    h = hours[rows]
    one = np.ones((rows.size, len(codes)), bool)
    col = lambda m: np.broadcast_to(np.asarray(m)[:, None], one.shape)   # noqa: E731
    stn = lambda m: np.broadcast_to(np.asarray(m)[None, :], one.shape)   # noqa: E731
    drv = model.read_drivers(data.DRIVERS)
    kp = drv.kp.reindex(hours).to_numpy()[rows]
    f107 = drv.f107.resample("1D").first().reindex(h.floor("D")).to_numpy()
    events = [s for s in spec["storms"] if s["split"] == target]
    peaks = [pd.Timestamp(s["t_min"]) for s in events]
    lo, hi = spec["storm_window_hours"]
    in_storm, unit = sc.storm_windows(h, peaks, lo, hi)
    lag = np.full(rows.size, np.nan)
    for j, t in enumerate(peaks):
        lag[unit == j] = ((h[unit == j] - t) / pd.Timedelta(hours=1)).to_numpy()
    all_peaks = [pd.Timestamp(s["t_min"]) for s in spec["storms"]]
    quiet = ~sc.storm_windows(h, all_peaks, lo, hi)[0] & (kp < sc.QUIET_KP)
    may = [j for j, s in enumerate(events) if s["t_min"].startswith("2024-05")]
    big = max(may or range(len(events)), key=lambda j: events[j]["kp_max"])
    qd = sc.qd_lat(lat, lon)
    band = sc.latitude_band(qd)
    ltf = (h.hour.to_numpy()[:, None] + lon[None, :] / 15.0) % 24
    phase_name = {"before": "storms, day before peak", "day1": "storms, first day",
                  "recovery": "storms, recovery"}
    readouts = {
        "all": (one, MIN_N),
        **{str(y): (col(h.year == y), MIN_N) for y in spec["year"][target]},
        "quiet": (col(quiet), MIN_N),
        "storms": (col(in_storm), MIN_N_STORM),
        **{phase_name[k]: (col(in_storm & (lag >= a) & (lag < b if k != "recovery"
                                                         else lag <= b)), MIN_N_STORM)
           for k, (a, b) in sc.STORM_PHASES.items()},
        f"largest storm {events[big]['t_min'][:10]}": (col(unit == big), MIN_N_STORM),
        "F10.7 < 150": (col(f107 < F107_EDGES[0]), MIN_N),
        "F10.7 150-200": (col((f107 >= F107_EDGES[0]) & (f107 < F107_EDGES[1])), MIN_N),
        "F10.7 >= 200": (col(f107 >= F107_EDGES[1]), MIN_N),
        "day": ((ltf >= 8) & (ltf < 16), MIN_N),
        "night": ((ltf >= 20) | (ltf < 4), MIN_N),
        **{f"latitude {b}": (stn(band == b), MIN_N) for b in ("low", "mid", "high")},
        "polar cap": (stn(np.abs(qd) >= sc.POLAR_QD), MIN_N),
        "new site, under 500 km": (stn(dist < DIST_EDGES[0]), MIN_N),
        "new site, 500-1500 km": (stn((dist >= DIST_EDGES[0]) & (dist < DIST_EDGES[1])),
                                  MIN_N),
        "new site, over 1500 km": (stn(dist >= DIST_EDGES[1]), MIN_N),
    }

    out_rows, summary, cis = [], {p: {} for p in PARAMS}, {}
    for i, p in enumerate(PARAMS):
        Ro = R[i][rows]
        g1, o2, o3, _ = bl.fit_offsets(R[i], fit_all, lt)
        err = {k: Ro - bl.offset(k, g1, o2, o3, lt)[rows]
               for k in ("pyiri", "station_offset", "station_lt_offset")}
        err["model"] = Ro - c_seen[:, i, :]
        err["model_new_site"] = Ro - c_new[:, i, :]
        err["global_offset"] = Ro.copy()
        for f in range(len(spec["station"]["folds"])):
            held = fold_of == f
            g1f = bl.fit_offsets(R[i], fit_all & ~held[None, :], lt)[0]
            err["global_offset"][:, held] = Ro[:, held] - g1f
        for name, (mask, min_n) in readouts.items():
            res = {k: bl.per_station_rmse(e, mask) for k, e in err.items()}
            rm = {k: v[0] for k, v in res.items()}
            bs = {k: v[2] for k, v in res.items()}
            n = res["pyiri"][1]
            summary[p][name] = {}
            for grp, keys in GROUPS.items():
                if name.startswith("new site") and grp == "seen":
                    continue
                s = summary[p][name][grp] = sc.summarize(rm, bs, n, min_n, keys)
                if s["scored"] == 0:
                    log(f"{p} {name}, {grp}: no station scored")
                    continue
                log(f"{p} {name}, {grp}: {s['scored']} stations scored")
                for k in keys:
                    x = s[k]
                    beats = ", ".join(f"beats {j} at {x[f'beats_{j}']}"
                                      for j in keys if j != k)
                    log(f"  {k:>17}: median {x['median']:.3f} {UNITS[p]}, mean "
                        f"{x['mean']:.3f}, share of PyIRI's MSE removed "
                        f"{x['share_removed']:+.3f}, median bias {x['median_bias']:+.3f}; "
                        f"{beats}")
            for k in err:
                for c in range(len(codes)):
                    out_rows.append({"readout": name, "param": p, "station": codes[c],
                                     "model": k, "n": int(res[k][1][c]),
                                     "rmse": float(rm[k][c]) if res[k][1][c] else np.nan,
                                     "bias": float(bs[k][c]) if res[k][1][c] else np.nan,
                                     "qd_lat": float(qd[c]), "group": int(fold_of[c]) + 1,
                                     "nearest_train_km": float(dist[c])})
        # 95% interval on each model's median RMSE in storms, resampling storms
        per = {k: np.stack([bl.sse_n(e, col(unit == j))[:2] for j in range(len(events))])
               for k, e in err.items()}
        cis[p] = sc.median_ci(per, MIN_N_STORM)
        log(f"{p} storms, 95% interval of the median RMSE over {len(events)} storms: "
            + ", ".join(f"{k} {a:.3f} to {b:.3f}" for k, (a, b) in cis[p].items()))

    log("headline, foF2 and hmF2 (a sign test across stations, 5% level):")
    for p in PARAMS:
        for name, grp, mod, bar in (("all", "seen", "model", "station_offset"),
                                    ("all", "new site", "model_new_site", "pyiri"),
                                    ("storms", "seen", "model", "station_offset")):
            s = summary[p][name][grp]
            n, x = s["scored"], s[mod]
            k = sc.k_needed(n)
            wins = x[f"beats_{bar}"]
            better = x["median"] < s[bar]["median"] and wins >= k
            log(f"  {p} {name}, {grp}: {mod} median {x['median']:.3f} against {bar} "
                f"{s[bar]['median']:.3f}, beats it at {wins} of {n} (significant from "
                f"{k}) -> {'better' if better else 'not shown better'}")

    pd.DataFrame(out_rows).to_csv(os.path.join(out, "per_station.csv"), index=False,
                                  lineterminator="\n")
    try:
        models = os.path.relpath(os.path.abspath(args.models), ROOT)
    except ValueError:                   # Windows: a folder on another drive
        models = os.path.abspath(args.models)
    models = models.replace(os.sep, "/")
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump({"split": args.split, "years": spec["year"][target],
                   "models": models,
                   "summary": summary, "storm_median_ci": cis}, fh, indent=1, default=str)
    log(f"wrote {out}/per_station.csv and summary.json")


if __name__ == "__main__":
    main()
