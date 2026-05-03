"""Q4: PPR-mass distribution at H4 vs H6 vs H8 (under uniform teleport over rulings).

H4 nodes should be strong attractors (every ruling under heading XXXX flows
mass to the H4 anchor); H8 leaves should hold proportionally less mass. The
gradient motivates the per-level evaluation framework: graph signal helps
most where the level is the right *granularity* of the precedent network's
attractor structure.

Output:
  parallel-track-HPN/outputs/figures/centrality_by_level.{pdf,png}
  parallel-track-HPN/outputs/tables/centrality_by_level.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from data import load_hpn_data  # noqa: E402
from leaf_retrievers.hpn_ppr import _build_extended_adj, _personalized_pagerank  # noqa: E402

OUT_FIG = _HERE.parent / "outputs" / "figures"
OUT_TBL = _HERE.parent / "outputs" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TBL.mkdir(parents=True, exist_ok=True)


def main():
    data = load_hpn_data()
    M, _, n_r, n_l, n_6, n_4 = _build_extended_adj(data)

    # Uniform teleport over rulings (the "standard" PageRank with prior on the
    # ruling block). Captures average centrality without query-specific seeding.
    teleport = np.zeros(M.shape[0])
    teleport[:n_r] = 1.0
    teleport /= teleport.sum()
    p = _personalized_pagerank(M, teleport, alpha=0.85, max_iter=80, tol=1e-7)

    rulings = p[:n_r]
    leaves = p[n_r:n_r + n_l]
    h6 = p[n_r + n_l:n_r + n_l + n_6]
    h4 = p[n_r + n_l + n_6:]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    log_pos = np.geomspace(1e-7, 1e-1, 50)
    for arr, label, color in [
        (rulings, f"ruling (n={n_r})", "C0"),
        (leaves, f"H8 leaf (n={n_l})", "C2"),
        (h6, f"H6 (n={n_6})", "C1"),
        (h4, f"H4 (n={n_4})", "C3"),
    ]:
        nz = arr[arr > 0]
        if len(nz) == 0:
            continue
        ax.hist(nz, bins=log_pos, alpha=0.6, label=label, color=color, edgecolor="black")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("PPR mass (uniform teleport over rulings)")
    ax.set_ylabel("number of nodes")
    ax.set_title("PPR-mass distribution by node type\n"
                  "(H4 nodes attract proportionally more mass than H8 leaves)")
    ax.legend(framealpha=0.92, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "centrality_by_level.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIG / "centrality_by_level.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for label, arr in [("ruling", rulings), ("h8_leaf", leaves),
                        ("h6", h6), ("h4", h4)]:
        rows.append({
            "node_type": label, "n": len(arr),
            "mean": f"{arr.mean():.3e}",
            "median": f"{np.median(arr):.3e}",
            "max": f"{arr.max():.3e}",
            "share_of_total_mass": f"{arr.sum():.4f}",
        })
    with (OUT_TBL / "centrality_by_level.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("PPR-mass shares (uniform teleport over rulings):")
    for r in rows:
        print(f"  {r['node_type']:<10} n={r['n']:<6}  mean={r['mean']}  "
              f"share={r['share_of_total_mass']}")
    print(f"wrote {OUT_FIG}/centrality_by_level.{{pdf,png}}")
    print(f"wrote {OUT_TBL}/centrality_by_level.csv")


if __name__ == "__main__":
    main()
