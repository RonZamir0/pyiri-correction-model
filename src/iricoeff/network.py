"""The correction network and its training loop.

The network maps one hour's space-weather inputs to a correction of PyIRI's
spherical-harmonic coefficients for foF2 and hmF2 (degrees 0 to 8, 81 modes
each). It never sees a location: the frozen basis turns the coefficient
correction into a correction at each station (``forward``) or at any
latitude and longitude (``iricoeff.model.predict``).

The output layer starts at zero, so an untrained network returns PyIRI
unchanged, and training only has to learn the departure from it.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch

PARAMS = ("foF2", "hmF2")
LMAX, N_MODES = 8, 81
HIDDEN = 64
LR, WEIGHT_DECAY, BATCH = 1e-3, 1e-4, 256
MAX_EPOCHS, PATIENCE = 200, 20


class Net(torch.nn.Module):
    """Two hidden layers of 64 with GELU; output scaled per parameter.

    ``scale`` is the standard deviation of PyIRI's error in the training
    data, per parameter, so the output layer works in units of that error.
    """

    def __init__(self, n_in: int, scale):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Linear(n_in, HIDDEN), torch.nn.GELU(),
            torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.GELU())
        self.head = torch.nn.Linear(HIDDEN, len(PARAMS) * N_MODES)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)
        self.register_buffer("scale", torch.tensor(np.asarray(scale),
                                                   dtype=torch.float32))

    def coefficients(self, x):
        """x (B, n_in) -> coefficient correction (B, param, mode)."""
        dC = self.head(self.body(x)).view(-1, len(PARAMS), N_MODES)
        return dC * self.scale[None, :, None]

    def forward(self, x, F):
        """x (B, n_in), basis F (B, station, mode) -> correction (B, param, station)."""
        return torch.einsum("bpk,bsk->bps", self.coefficients(x), F)


def fit_standardization(X, groups, fit_rows) -> dict:
    """One mean and SD per input group over the training hours, shared by all
    its lags. Day of year (sine and cosine) is already on a unit scale."""
    stats = {}
    for k in pd.unique(groups):
        if k == "doy":
            continue
        v = X[fit_rows][:, groups == k]
        stats[k] = (float(np.nanmean(v)), float(np.nanstd(v)))
    return stats


def standardize(X, groups, stats: dict):
    X = X.copy()
    for k, (mu, sd) in stats.items():
        cols = groups == k
        X[:, cols] = (X[:, cols] - mu) / sd
    return X


def masked_loss(corr, R, var):
    """Mean squared error over the station-hours that have a label, per
    parameter, divided by that parameter's error variance, summed."""
    m = torch.isfinite(R)
    sq = torch.where(m, (torch.nan_to_num(R) - corr) ** 2, torch.zeros_like(corr))
    per = sq.sum((0, 2)) / m.sum((0, 2)).clamp(min=1)
    return (per / var).sum()


def correction(net, X, F_of, rows, chunk=2048):
    """The network's correction at every station for the given hours,
    (row, param, station)."""
    out = []
    with torch.no_grad():
        for i in range(0, rows.size, chunk):
            r = rows[i:i + chunk]
            out.append(net(X[r], F_of(r)))
    return torch.cat(out).numpy()


def pooled_loss(net, X, F_of, Rt, rows, var):
    """The training loss over a whole set, pooled over all its station-hours."""
    c = torch.from_numpy(correction(net, X, F_of, rows))
    R = Rt[rows]
    m = torch.isfinite(R)
    sq = torch.where(m, (torch.nan_to_num(R) - c) ** 2, torch.zeros_like(c))
    return float(((sq.sum((0, 2)) / m.sum((0, 2))) / var).sum())


def train(seed, X, F_of, Rt, tr, va, var, scale, max_epochs=MAX_EPOCHS, log=print,
          monitor=None):
    """AdamW with early stopping on the validation rows ``va``.

    X (hour, input) and Rt (hour, param, station) are tensors; F_of(rows)
    returns the basis (row, station, mode) for those hours. Returns the
    network at its best validation epoch, that epoch, and the loss curve.
    ``monitor`` maps a name to more rows whose pooled loss is logged after
    every epoch; it never affects training or stopping.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(X.shape[1], scale)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    def watch():
        return {f"{k}_pooled": pooled_loss(net, X, F_of, Rt, v, var)
                for k, v in (monitor or {}).items()}

    best = pooled_loss(net, X, F_of, Rt, va, var)
    best_state, best_epoch, curve = copy.deepcopy(net.state_dict()), 0, []
    curve.append({"epoch": 0, "train": pooled_loss(net, X, F_of, Rt, tr, var),
                  "val": best, **watch()})
    log(f"  seed {seed} epoch 0: train {curve[0]['train']:.4f} val {best:.4f}")
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        net.train()
        order = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, order.size, BATCH):
            b = order[i:i + BATCH]
            loss = masked_loss(net(X[b], F_of(b)), Rt[b], var)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        net.eval()
        v = pooled_loss(net, X, F_of, Rt, va, var)
        curve.append({"epoch": ep, "train_batch_mean": tot / nb, "val": v, **watch()})
        if v < best:
            best, best_state, best_epoch = v, copy.deepcopy(net.state_dict()), ep
        if ep % 5 == 0 or ep == 1:
            log(f"  seed {seed} epoch {ep}: train {tot / nb:.4f} val {v:.4f} "
                f"best {best:.4f} at {best_epoch} ({time.time() - t0:.1f} s)")
        if ep - best_epoch >= PATIENCE:
            break
    net.load_state_dict(best_state)
    log(f"  seed {seed}: stopped at epoch {ep}, best epoch {best_epoch}, val {best:.4f}")
    return net, best_epoch, curve
