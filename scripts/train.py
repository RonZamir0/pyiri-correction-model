"""Train the model: the ensemble that ships, and the per-group networks.

Trains, on the training years (2010 to 2022 less 2014 and 2017) with early
stopping on the validation years (2014 and 2017):

- the model: 5 networks (seeds 0 to 4) on all 103 stations, whose mean
  correction is the released model, written to <out>/model_seen_seed*.pt;
- 15 networks for scoring stations a network never saw: for each of the 5
  station groups in splits/v4.json, 3 seeds trained without that group's
  stations, written to <out>/folds/model_fold<k>_seed*.pt.

Test-year labels (2023 and 2024) are blanked when the data load and are
never read. Loss curves are written to <out>/curves/ (CSV) and
<out>/training_curves/ (PNG). About 30 minutes on a laptop CPU, plus a
few minutes the first time to build the data cache.

    python scripts/train.py                          # writes runs/train/
    python scripts/train.py --smoke --out runs/smoke # 1 seed, 3 epochs, a quick test

Then score the result with ``scripts/evaluate.py --models runs/train``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from baselines import check_data                          # noqa: E402
from iricoeff import data                                # noqa: E402
from iricoeff import network as nw                       # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.network import PARAMS                      # noqa: E402
from iricoeff.plots import plot_training                 # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEEN_SEEDS, FOLD_SEEDS = (0, 1, 2, 3, 4), (0, 1, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "train"))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEN_SEEDS),
                    help="seeds of the model on all stations (default 0 to 4)")
    ap.add_argument("--fold-seeds", type=int, nargs="*", default=list(FOLD_SEEDS),
                    help="seeds of each station group's network (default 0 to 2)")
    ap.add_argument("--folds", type=int, nargs="*", default=None,
                    help="station groups to train, 1 to 5 (default all; none: --folds)")
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed, 3 epochs, the model and group 1 only")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "folds"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "curves"), exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)
    log = lambda s: print(s, flush=True)                            # noqa: E731
    t_start = time.time()

    hours, obs, pyiri, fsh, codes, lat, lon, spec = data.load(lock_test=True, log=log)
    locked = hours.year.isin(spec["year"][sp.TEST])
    n_leak = int(np.isfinite(obs[:, locked]).sum())
    log(f"check test-year labels readable: {n_leak} -> {'ok' if n_leak == 0 else 'LEAK'}")
    if n_leak:
        sys.exit("a test-year label is readable; stop")
    R = (obs - pyiri).astype(np.float64)
    del obs
    lab = sp.time_labels(spec, "year", hours).to_numpy()
    lt = data.local_time(hours, lon)
    ok = check_data(R, lt, np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape),
                    np.broadcast_to((lab == sp.VAL)[:, None], lt.shape), log)
    fsh = np.array(fsh)                  # a writable copy of the cache's memory map
    m0 = float(np.abs(fsh[..., 0] - 1).max())
    ok &= m0 < 1e-6
    log(f"check basis mode 0 is 1 everywhere: max |value - 1| {m0:.2e}")
    if not ok:
        sys.exit("check failed: the data differ from the released dataset")

    X_raw, groups = data.inputs(hours)
    valid = np.isfinite(X_raw).all(1) & np.isfinite(pyiri).all((0, 2))
    any_label = np.isfinite(R).any((0, 2))
    tr0, va0 = valid & (lab == sp.TRAIN), valid & (lab == sp.VAL)
    stats = nw.fit_standardization(X_raw, groups, np.flatnonzero(tr0 & any_label))
    X = nw.standardize(X_raw, groups, stats)
    rows_val = np.flatnonzero(va0)
    log(f"stations {len(codes)}, inputs {X.shape[1]}, train hours "
        f"{int((tr0 & any_label).sum())}, validation hours {rows_val.size}, hours "
        f"dropped for missing inputs or PyIRI {int((~valid).sum())}")

    Xt = torch.from_numpy(X.astype(np.float32))
    Ft = torch.from_numpy(fsh)
    m_idx = torch.from_numpy(((hours.year - hours.year[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731
    to_t = lambda a: torch.from_numpy(                              # noqa: E731
        np.ascontiguousarray(a.transpose(1, 0, 2)).astype(np.float32))

    fold_of = np.full(len(codes), -1)
    for f, fold in enumerate(spec["station"]["folds"]):
        for c in fold:
            fold_of[codes.index(c)] = f
    assert (fold_of >= 0).all(), "a station is in no group"

    epochs = 3 if args.smoke else nw.MAX_EPOCHS

    def run(name, Rk, held, seeds, title, folder):
        any_k = np.isfinite(Rk).any((0, 2))
        tr, va = np.flatnonzero(tr0 & any_k), np.flatnonzero(va0 & any_k)
        sd = np.array([np.nanstd(Rk[i][tr]) for i in range(len(PARAMS))])
        var = torch.tensor(sd ** 2, dtype=torch.float32)
        Rt = to_t(Rk)
        leak = int(torch.isfinite(Rt[np.concatenate([tr, va])][:, :, torch.from_numpy(held)]).sum())
        log(f"{name}: train {tr.size} hours, validation {va.size}; error scale foF2 "
            f"{sd[0]:.3f} MHz, hmF2 {sd[1]:.3f} km; check labels of held-out stations "
            f"in training {leak} -> {'ok' if leak == 0 else 'LEAK'}")
        if leak:
            sys.exit("held-out labels reach training; stop")
        torch.manual_seed(0)
        c0 = nw.correction(nw.Net(X.shape[1], sd), Xt, F_of, rows_val)
        log(f"check untrained network returns PyIRI: max |correction| {np.abs(c0).max():.2e}")
        if np.abs(c0).max() > 1e-6:
            sys.exit("untrained network is not zero; stop")
        curves = {}
        for seed in seeds:
            t0 = time.time()
            net, best_ep, curve = nw.train(seed, Xt, F_of, Rt, tr, va, var, sd, epochs,
                                           log, monitor={"train": tr})
            curves[f"seed {seed}"] = pd.DataFrame(curve)
            curves[f"seed {seed}"].to_csv(
                os.path.join(args.out, "curves", f"{name}_seed{seed}.csv"), index=False,
                lineterminator="\n")
            torch.save({"state_dict": net.state_dict(), "input_stats": stats,
                        "groups": groups.tolist(), "codes": codes, "scale": sd.tolist(),
                        "held_out": [codes[c] for c in np.flatnonzero(held)],
                        "splits": "splits/v4.json", "window_days": 1},
                       os.path.join(folder, f"model_{name}_seed{seed}.pt"))
            log(f"  {name} seed {seed}: best epoch {best_ep}, "
                f"{(time.time() - t0) / 60:.1f} min")
        plot_training(curves, title + (" (smoke test)" if args.smoke else ""),
                      os.path.join(args.out, "training_curves", f"{name}.png"))

    seen_seeds = args.seeds[:1] if args.smoke else args.seeds
    fold_seeds = args.fold_seeds[:1] if args.smoke else args.fold_seeds
    folds = ([1] if args.smoke else args.folds if args.folds is not None
             else range(1, len(spec["station"]["folds"]) + 1))
    if seen_seeds:
        run("seen", R, np.zeros(len(codes), bool), seen_seeds,
            f"Model on all {len(codes)} stations, one panel per seed\n"
            "trained 2010 to 2022 less 2014 and 2017; validation 2014 and 2017",
            args.out)
    for k in folds:
        held = fold_of == k - 1
        Rf = R.copy()
        Rf[:, :, held] = np.nan
        run(f"fold{k}", Rf, held, fold_seeds,
            f"Network trained without station group {k} ({int(held.sum())} "
            f"stations)\ntrained on the other {int((~held).sum())}; validation 2014 and "
            f"2017 at those stations", os.path.join(args.out, "folds"))
        del Rf
    log(f"done in {(time.time() - t_start) / 60:.1f} min; networks in {args.out}")


if __name__ == "__main__":
    main()
