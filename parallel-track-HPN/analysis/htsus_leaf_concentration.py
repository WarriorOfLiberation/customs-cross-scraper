"""Q1: HTSUS-leaf-frequency distribution in CBP CROSS.

How concentrated is the corpus across HTSUS leaves? A heavy long tail
means many leaves have ≤3 ruling examples — those leaves can't be
reliably represented by a per-leaf prototype embedding without graph
smoothing. Motivates HPN's taxonomy edges and PPR's neighborhood-based
mass propagation.

Output:
  parallel-track-HPN/outputs/figures/leaf_concentration.{pdf,png}
  parallel-track-HPN/outputs/tables/leaf_concentration.csv
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from data import load_hpn_data  # noqa: E402

OUT_FIG = _HERE.parent / "outputs" / "figures"
OUT_TBL = _HERE.parent / "outputs" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TBL.mkdir(parents=True, exist_ok=True)


def main():
    data = load_hpn_data()
    counts = Counter(data.classifies_into.values())
    freqs = sorted(counts.values(), reverse=True)
    n_leaves = len(freqs)
    n_rulings = sum(freqs)

    # Bucket
    bucket_edges = [(1, 1), (2, 4), (5, 9), (10, 24), (25, 99), (100, max(freqs))]
    rows = []
    for lo, hi in bucket_edges:
        n = sum(1 for f in freqs if lo <= f <= hi)
        share = sum(f for f in freqs if lo <= f <= hi) / max(1, n_rulings)
        rows.append((f"{lo}-{hi}" if lo != hi else str(lo), n,
                     n / max(1, n_leaves) * 100, share * 100))

    # Cumulative coverage curve
    sorted_desc = np.array(freqs)
    cum = np.cumsum(sorted_desc) / sorted_desc.sum()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Panel 1: histogram on log scale
    ax = axes[0]
    ax.hist(freqs, bins=np.logspace(0, np.log10(max(freqs) + 1), 30),
            color="C0", edgecolor="black", alpha=0.85)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("rulings per HTSUS leaf")
    ax.set_ylabel("number of leaves")
    ax.set_title(f"Leaf-frequency distribution (n_leaves={n_leaves:,})")
    ax.grid(True, alpha=0.3)

    # Panel 2: cumulative coverage
    ax = axes[1]
    xs = np.arange(1, len(cum) + 1)
    ax.plot(xs, cum, color="C3", lw=2)
    ax.set_xlabel("number of top-frequency leaves")
    ax.set_ylabel("cumulative fraction of classified rulings")
    # Mark where 50% / 80% / 95% are reached
    for tgt, color in [(0.5, "k"), (0.8, "gray"), (0.95, "lightgray")]:
        idx = int(np.searchsorted(cum, tgt))
        ax.axhline(tgt, color=color, lw=0.5, linestyle="--")
        ax.axvline(idx, color=color, lw=0.5, linestyle="--")
        ax.annotate(f"{int(tgt * 100)}% @ top {idx} leaves",
                    xy=(idx, tgt), xytext=(idx + 50, tgt - 0.06),
                    fontsize=8, color=color)
    ax.set_xscale("log")
    ax.set_title("Cumulative coverage by leaf rank")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_FIG / "leaf_concentration.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIG / "leaf_concentration.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # CSV
    with (OUT_TBL / "leaf_concentration.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frequency_bucket", "n_leaves", "pct_of_leaves", "pct_of_rulings"])
        for r in rows:
            w.writerow([r[0], r[1], f"{r[2]:.1f}", f"{r[3]:.1f}"])

    print(f"n_leaves = {n_leaves:,}, n_classified_rulings = {n_rulings:,}")
    print(f"top-100 leaves cover {cum[99]*100:.1f}% of rulings")
    print(f"top-500 leaves cover {cum[499]*100:.1f}% of rulings")
    print(f"leaves with ≤3 examples: {sum(1 for f in freqs if f <= 3):,} "
          f"({100*sum(1 for f in freqs if f <= 3)/n_leaves:.1f}%)")
    print(f"wrote {OUT_FIG}/leaf_concentration.{{pdf,png}}")
    print(f"wrote {OUT_TBL}/leaf_concentration.csv")


if __name__ == "__main__":
    main()
