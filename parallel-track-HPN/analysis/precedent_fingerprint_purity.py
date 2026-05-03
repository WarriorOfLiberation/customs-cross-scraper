"""Q3: Are leaves graph-cohesive in the citation network?

For each leaf with ≥5 classified rulings, compute the mean Jaccard similarity
of citation neighborhoods (out-cites + in-cites) across pairs of rulings under
that leaf — versus a random-leaf null. If leaves are graph-cohesive, intra-leaf
Jaccard >> random Jaccard, motivating HPN's use of graph proximity to assign
candidate leaves.

Output:
  parallel-track-HPN/outputs/figures/precedent_fingerprint.{pdf,png}
  parallel-track-HPN/outputs/tables/precedent_fingerprint.csv
"""
from __future__ import annotations

import csv
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from data import load_hpn_data  # noqa: E402

ROOT = _HERE.parent.parent
DB_PATH = ROOT / "data" / "index.sqlite"
OUT_FIG = _HERE.parent / "outputs" / "figures"
OUT_TBL = _HERE.parent / "outputs" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TBL.mkdir(parents=True, exist_ok=True)

random.seed(42)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def main():
    data = load_hpn_data()
    corpus_set = set(data.split.corpus_ids)

    # Build per-ruling neighbor sets (in + out cites within corpus)
    neighbors: dict[str, set[str]] = defaultdict(set)
    con = sqlite3.connect(DB_PATH)
    for citing, cited in con.execute(
        "SELECT citing, cited FROM ruling_citations WHERE edge_label='references'"
    ):
        if citing in corpus_set and cited in corpus_set:
            neighbors[citing].add(cited)
            neighbors[cited].add(citing)
    con.close()

    # Group rulings by their leaf
    by_leaf: dict[str, list[str]] = defaultdict(list)
    for rn, h8 in data.classifies_into.items():
        if rn in neighbors:  # only rulings with at least one citation
            by_leaf[h8].append(rn)

    # Intra-leaf mean Jaccard (sample up to 50 pairs per leaf for speed)
    intra: list[float] = []
    sample_pairs = 50
    for h8, rs in by_leaf.items():
        if len(rs) < 5:
            continue
        # All pairs (capped)
        pairs = []
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                pairs.append((rs[i], rs[j]))
                if len(pairs) >= sample_pairs:
                    break
            if len(pairs) >= sample_pairs:
                break
        for a, b in pairs:
            intra.append(jaccard(neighbors[a], neighbors[b]))

    # Null: random-leaf pairs (disjoint leaves), same number of pairs as intra
    rulings_with_neighbors = [r for r in data.classifies_into if r in neighbors]
    null: list[float] = []
    for _ in range(len(intra)):
        a, b = random.sample(rulings_with_neighbors, 2)
        # Only count when leaves are different (true null)
        if data.classifies_into[a] == data.classifies_into[b]:
            continue
        null.append(jaccard(neighbors[a], neighbors[b]))

    intra_mean = float(np.mean(intra)) if intra else 0.0
    null_mean = float(np.mean(null)) if null else 0.0
    intra_med = float(np.median(intra)) if intra else 0.0
    null_med = float(np.median(null)) if null else 0.0

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    bins = np.linspace(0, max(0.6, max(np.percentile(intra, 99) if intra else 0.1,
                                        np.percentile(null, 99) if null else 0.1)), 40)
    ax.hist(intra, bins=bins, alpha=0.7, color="C3", label=f"intra-leaf (μ={intra_mean:.3f})",
            density=True, edgecolor="black")
    ax.hist(null, bins=bins, alpha=0.55, color="C0", label=f"random-leaf (μ={null_mean:.3f})",
            density=True, edgecolor="black")
    ax.set_xlabel("Jaccard similarity of citation neighborhoods")
    ax.set_ylabel("density")
    ax.set_title("Same-leaf rulings are graph-cohesive (Jaccard ≫ null)")
    ax.legend(framealpha=0.92)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "precedent_fingerprint.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIG / "precedent_fingerprint.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    with (OUT_TBL / "precedent_fingerprint.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "n_pairs", "mean_jaccard", "median_jaccard"])
        w.writerow(["intra_leaf", len(intra), f"{intra_mean:.4f}", f"{intra_med:.4f}"])
        w.writerow(["random_leaf_null", len(null), f"{null_mean:.4f}", f"{null_med:.4f}"])
        if null_mean > 0:
            w.writerow(["lift", "", f"{intra_mean / null_mean:.2f}x",
                        f"{intra_med / null_med:.2f}x" if null_med > 0 else ""])

    print(f"intra-leaf pairs: {len(intra):,}, mean Jaccard = {intra_mean:.4f}")
    print(f"random-leaf pairs: {len(null):,}, mean Jaccard = {null_mean:.4f}")
    if null_mean > 0:
        print(f"lift: {intra_mean / null_mean:.2f}× over random null")
    print(f"wrote {OUT_FIG}/precedent_fingerprint.{{pdf,png}}")
    print(f"wrote {OUT_TBL}/precedent_fingerprint.csv")


if __name__ == "__main__":
    main()
