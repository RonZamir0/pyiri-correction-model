"""Training curves: train and validation loss against epoch.

One panel per network, sharing the y axis. Each line is the training loss
pooled over the whole set after that epoch; the dotted line marks the epoch
early stopping kept.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import pandas as pd                                      # noqa: E402

SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
SERIES = (("train_pooled", "train", "#2a78d6"), ("val", "validation", "#eb6834"),
          ("test_pooled", "test", "#1baf7a"))


def plot_training(curves: dict, title: str, out: str) -> None:
    """curves maps a panel label to a curve DataFrame (one network each)."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    n = len(curves)
    # at least 8 inches wide, so a one-panel figure still fits its title
    fig, axes = plt.subplots(1, n, figsize=(max(3.6 * n + 0.6, 8.0), 3.8), sharey=True,
                             facecolor=SURFACE, squeeze=False)
    for ax, (label, c) in zip(axes[0], curves.items()):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        best = int(c.loc[c.val.idxmin(), "epoch"])
        ax.axvline(best, color=INK_2, linewidth=1, linestyle=(0, (1, 2)), zorder=1)
        ax.text(best, 1.0, f" best {best}", transform=ax.get_xaxis_transform(),
                color=INK_2, fontsize=8.5, va="top", ha="left")
        for col, name, color in SERIES:
            if col not in c:
                continue
            ax.plot(c.epoch, c[col], color=color, linewidth=2, label=name, zorder=3)
            ax.text(c.epoch.iloc[-1], c[col].iloc[-1], f" {name}", color=INK_2,
                    fontsize=8.5, va="center", ha="left", zorder=4)
        ax.set_xlim(0, c.epoch.iloc[-1] * 1.22 + 1)
        ax.set_title(label, loc="left", color=INK, fontsize=10.5)
        ax.set_xlabel("epoch", color=INK_2)
    axes[0][0].set_ylabel("loss: foF2 + hmF2 squared error,\nscaled by PyIRI's error",
                          color=INK_2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False,
               fontsize=8.5, labelcolor=INK_2)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97 - 0.05 * title.count("\n")))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
