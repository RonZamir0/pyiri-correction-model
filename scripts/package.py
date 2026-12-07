"""Package a trained model as a release folder with a manifest.

Copies the networks from a training run (``scripts/train.py``) unchanged,
the 5 seen networks into <out>/ and the 15 station-group networks into
<out>/folds/, and writes <out>/manifest.json: the version, the inputs in
order with their standardization, the output scale, each file's sha256,
the data it trained on, the hmF2 fallback and the headline test scores.
``iricoeff.model.load`` checks the hashes and applies the fallback.

    python scripts/package.py --source runs/train --out models/v2 --version 2.0 \
        --scores runs/evaluate_test/summary.json \
        --snapshot pyiri-correction-data-v1.tar.gz

It refuses to write over a folder that already holds a packaged model
(such as the release, models/v1) unless --force is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from iricoeff import data, model                         # noqa: E402
from iricoeff.model import sha256                        # noqa: E402
from iricoeff.network import HIDDEN                      # noqa: E402

SEEDS, FOLD_SEEDS, N_FOLDS = range(5), range(3), 5
HMF2_MAX_F107_81 = 157.0
TRAIN_YEARS = [y for y in range(2010, 2023) if y not in (2014, 2017)]
HEADLINE = {          # (parameter, readout, group, model column)
    "foF2, all test hours": ("foF2", "all", "seen", "model"),
    "foF2, station not seen": ("foF2", "all", "new site", "model_new_site"),
    "foF2, storms": ("foF2", "storms", "seen", "model"),
    "foF2, May 2024 storm": ("foF2", "largest storm 2024-05-11", "seen", "model"),
    "foF2, daily F10.7 200 or more": ("foF2", "F10.7 >= 200", "seen", "model"),
    "foF2, polar cap, station not seen": ("foF2", "polar cap", "new site",
                                          "model_new_site"),
    "hmF2, all test hours": ("hmF2", "all", "seen", "model"),
    "hmF2, station not seen": ("hmF2", "all", "new site", "model_new_site"),
    "hmF2, 2024": ("hmF2", "2024", "seen", "model"),
}


def input_names(groups) -> list[str]:
    """One name per input, newest first, matching ``model.features``."""
    names, seen = [], {}
    for g in groups:
        i = seen[g] = seen.get(g, -1) + 1
        names.append({"f107": f"f107 day-{i}", "f107_81": "f107_81 trailing",
                      "kp": f"kp block-{i + 1}", "dst": f"dst hour-{i + 1}",
                      "log1p_ae": f"log1p_ae hour-{i + 1}",
                      "doy": ("doy sin", "doy cos")[i] if g == "doy" else ""}[g])
    return names


def training_f107_81_max(drivers) -> float:
    hours = pd.DatetimeIndex(np.concatenate(
        [pd.date_range(f"{y}-01-01", f"{y}-12-31 23:00", freq="h") for y in TRAIN_YEARS]))
    X, g = model.features(drivers, hours)
    return float(np.nanmax(X[:, list(g).index("f107_81")]))


def text_sha256(path: str) -> str:
    """sha256 of a text file read with LF line endings, so a checkout with
    CRLF (git on Windows) hashes the same as one with LF."""
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def headline(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        s = json.load(fh)["summary"]
    out = {}
    for key, (p, readout, grp, col) in HEADLINE.items():
        r = s[p][readout][grp]
        out[key] = {"stations": r["scored"],
                    "pyiri_median_rmse": round(r["pyiri"]["median"], 3),
                    "model_median_rmse": round(r[col]["median"], 3),
                    "share_of_pyiri_mse_removed": round(r[col]["share_removed"], 3),
                    "beats_pyiri_at": r[col]["beats_pyiri"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.path.join(ROOT, "runs", "train"))
    ap.add_argument("--out", required=True, help="the release folder to write, e.g. models/v2")
    ap.add_argument("--version", required=True, help="the model version, e.g. 2.0")
    ap.add_argument("--scores", required=True,
                    help="the test-year summary.json from scripts/evaluate.py --split test")
    ap.add_argument("--snapshot", help="the data archive the model trained on, to hash")
    ap.add_argument("--force", action="store_true",
                    help="write over a folder that already holds a packaged model")
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "manifest.json")) and not args.force:
        sys.exit(f"{args.out} already holds a packaged model; choose another --out "
                 "or pass --force to replace it")
    os.makedirs(os.path.join(args.out, "folds"), exist_ok=True)

    names = ([f"model_seen_seed{s}.pt" for s in SEEDS]
             + [f"folds/model_fold{f}_seed{s}.pt" for f in range(1, N_FOLDS + 1)
                for s in FOLD_SEEDS])
    files, ref = {}, None
    for name in names:
        src = os.path.join(args.source, name)
        if not os.path.exists(src):          # a training run with folds alongside
            src = os.path.join(args.source, os.path.basename(name))
        dst = os.path.join(args.out, name)
        if not (os.path.exists(dst) and os.path.samefile(src, dst)):
            shutil.copyfile(src, dst)
        files[name] = sha256(dst)
        assert files[name] == sha256(src)
        ck = torch.load(src, weights_only=False)
        if ref is None:
            ref = ck
        elif ck["input_stats"] != ref["input_stats"] or list(ck["groups"]) != list(ref["groups"]):
            raise ValueError(f"{name}: inputs differ within the model")

    drivers = model.read_drivers(data.DRIVERS)
    groups = [str(g) for g in ref["groups"]]
    feat_groups = [str(g) for g in model.features(
        drivers, pd.DatetimeIndex(["2015-06-01 12:00"]))[1]]
    if groups != feat_groups:
        raise ValueError("saved input order differs from iricoeff.model.features")
    f107_max = training_f107_81_max(drivers)
    splits = os.path.join(ROOT, "splits", "v4.json")

    manifest = {
        "model_version": args.version,
        "pyiri_version": "0.1.7",
        "architecture": {"type": "MLP", "hidden": HIDDEN, "layers": 2, "activation": "GELU",
                         "lmax": model.LMAX,
                         "modes_per_parameter": model.N_MODES,
                         "outputs": list(model.PARAMS)},
        "output_scale": {p: float(v) for p, v in zip(model.PARAMS, ref["scale"])},
        "inputs": {"count": len(groups), "groups": groups, "names": input_names(groups),
                   "standardization": {str(k): {"mean": float(m), "sd": float(sd)}
                                       for k, (m, sd) in ref["input_stats"].items()},
                   "not_standardized": ["doy"],
                   "source": "OMNI2 hourly (iricoeff.fetch_drivers): f107 (1 AU "
                             "adjusted, daily, used from 21 UT), kp, dst, ae; "
                             "trailing 81-day F10.7 mean with at least 60 days"},
        "ensemble": {"seeds": list(SEEDS), "combine": "mean of coefficient corrections",
                     "files": {n: files[n] for n in names if not n.startswith("folds/")}},
        "fold_networks": {"use": "scoring stations a network never saw; not for "
                                 "prediction",
                          "seeds": list(FOLD_SEEDS),
                          "files": {n: files[n] for n in names if n.startswith("folds/")}},
        "training": {"splits": "splits/v4.json", "splits_sha256": text_sha256(splits),
                     "train_years": TRAIN_YEARS, "validation_years": [2014, 2017],
                     "test_years": [2023, 2024], "stations": len(ref["codes"]),
                     "label_screen": "station-years with more than 20% of daytime "
                                     "foF2 below 2 MHz removed",
                     "f107_81_max": round(f107_max, 1)},
        "hmf2_max_f107_81": HMF2_MAX_F107_81,
        "hmf2_fallback": "above this trailing 81-day F10.7 (sfu) predict returns "
                         "PyIRI's hmF2 unchanged, since training reached "
                         f"{f107_max:.1f} sfu; the limit was set after seeing the "
                         "test scores",
        "test_scores": {"years": [2023, 2024], "units": {"foF2": "MHz", "hmF2": "km"},
                        "note": "median over stations of per-station RMSE; the "
                                "model is scored without the hmF2 fallback; "
                                "'station not seen' scores each station with the "
                                "fold network trained without it",
                        "readouts": headline(args.scores)},
    }
    if args.snapshot:
        manifest["training"]["data_snapshot"] = os.path.basename(args.snapshot)
        manifest["training"]["data_snapshot_sha256"] = sha256(args.snapshot)
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    print(f"wrote {args.out}: {len(files)} networks, {len(groups)} inputs, "
          f"training f107_81 max {f107_max:.1f}")


if __name__ == "__main__":
    main()
