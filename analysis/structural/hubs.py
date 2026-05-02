"""Q5: Hub characterization.

Goals:
  - Catalogue top-100 hubs by in-degree (citations received).
  - Stratify by ruling type, era, HTS chapter, revoked-status.
  - Compare in-degree centrality vs PageRank vs betweenness — do rankings agree?
  - Age-controlled centrality: in-degree per year of existence (corrects for
    "old rulings have more time to accumulate citations" confound).

Output:
  outputs/tables/hubs_top100.csv         catalogue (rn, year, type, chapter, in_deg, PR, BC)
  outputs/tables/hub_centrality_overlap.csv   Jaccard between top-50 lists by metric
  outputs/tables/age_controlled_top100.csv    by in_deg / years_since_issuance
  outputs/figures/centrality_overlap.pdf      Venn / heatmap of hub overlaps
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from analysis.load import OUTPUTS, load_graph, references_only

TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"
CURRENT_YEAR = 2026


def main() -> None:
    G_multi = load_graph()
    G_ref = references_only(G_multi)

    # In-degree
    in_deg = dict(G_ref.in_degree())

    # PageRank — needs a directed graph with reverse semantics (PR = "important to cite")
    print("Computing PageRank...")
    pr = nx.pagerank(G_ref, alpha=0.85, max_iter=200)

    # Betweenness — full BC on 14k nodes is expensive; use sampled approximation
    print("Computing approximate betweenness centrality (k=500 sample)...")
    bc = nx.betweenness_centrality(G_ref, k=500, seed=42, normalized=True)

    # ---- Top-100 by in-degree
    top_in = sorted(in_deg.items(), key=lambda x: -x[1])[:100]

    rows = []
    for rn, deg in top_in:
        attrs = G_ref.nodes[rn]
        year = attrs.get("year")
        age = (CURRENT_YEAR - int(year)) if year else None
        rows.append({
            "ruling_number": rn,
            "in_degree": deg,
            "pagerank": round(pr.get(rn, 0), 6),
            "betweenness_approx": round(bc.get(rn, 0), 6),
            "ruling_type": attrs.get("ruling_type"),
            "year": int(year) if year else None,
            "age_years": age,
            "in_deg_per_year": round(deg / age, 3) if age and age > 0 else None,
            "chapter": attrs.get("chapter"),
            "section": attrs.get("section"),
            "subject": (attrs.get("subject") or "")[:120],
        })
    with open(TABLES / "hubs_top100.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # ---- Centrality-metric overlap
    by_in = set(rn for rn, _ in top_in[:50])
    by_pr = set(rn for rn, _ in sorted(pr.items(), key=lambda x: -x[1])[:50])
    by_bc = set(rn for rn, _ in sorted(bc.items(), key=lambda x: -x[1])[:50])

    overlap = []
    for a_name, a in [("in_deg", by_in), ("pagerank", by_pr), ("betweenness", by_bc)]:
        for b_name, b in [("in_deg", by_in), ("pagerank", by_pr), ("betweenness", by_bc)]:
            jacc = len(a & b) / len(a | b) if (a | b) else 0
            overlap.append({"a": a_name, "b": b_name, "jaccard@50": round(jacc, 3),
                            "intersection": len(a & b)})
    with open(TABLES / "hub_centrality_overlap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=overlap[0].keys())
        w.writeheader()
        w.writerows(overlap)

    # ---- Age-controlled top-100
    age_normed = []
    for rn, deg in in_deg.items():
        if deg < 3:  # filter trivial
            continue
        year = G_ref.nodes[rn].get("year")
        if not year:
            continue
        age = CURRENT_YEAR - int(year)
        if age < 3:  # too new to compare fairly
            continue
        age_normed.append((rn, deg, age, deg / age))
    age_normed.sort(key=lambda x: -x[3])

    age_rows = []
    for rn, deg, age, rate in age_normed[:100]:
        attrs = G_ref.nodes[rn]
        age_rows.append({
            "ruling_number": rn,
            "in_degree": deg,
            "age_years": age,
            "in_deg_per_year": round(rate, 3),
            "ruling_type": attrs.get("ruling_type"),
            "year": int(attrs.get("year")) if attrs.get("year") else None,
            "chapter": attrs.get("chapter"),
            "section": attrs.get("section"),
            "subject": (attrs.get("subject") or "")[:120],
        })
    with open(TABLES / "age_controlled_top100.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=age_rows[0].keys())
        w.writeheader()
        w.writerows(age_rows)

    # ---- Plot centrality overlap as a 3x3 heatmap
    metrics = ["in_deg", "pagerank", "betweenness"]
    M = np.zeros((3, 3))
    for r in overlap:
        M[metrics.index(r["a"]), metrics.index(r["b"])] = r["jaccard@50"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                    color="white" if M[i,j] < 0.6 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(metrics)
    ax.set_yticks(range(3)); ax.set_yticklabels(metrics)
    ax.set_title("Top-50 hub overlap (Jaccard)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(FIGURES / "centrality_overlap.pdf")
    plt.savefig(FIGURES / "centrality_overlap.png", dpi=150)
    plt.close()

    # ---- Print summary
    def _s(v, default="NA"):
        return default if v is None else str(v)

    print("\n=== Top 20 hubs by in-degree ===")
    for r in rows[:20]:
        print(f"  {r['ruling_number']:10s}  {_s(r['ruling_type']):8s}  "
              f"yr={_s(r['year'])}  ch={_s(r['chapter']):>5}  "
              f"in_deg={r['in_degree']:>3}  pr={r['pagerank']:.5f}  "
              f"bc={r['betweenness_approx']:.5f}  {(r['subject'] or '')[:60]}")

    type_counter = Counter(r["ruling_type"] for r in rows)
    chapter_counter = Counter(r["chapter"] for r in rows if r["chapter"])
    decade_counter = Counter((r["year"] // 10) * 10 for r in rows if r["year"])

    print("\n=== Top-100 hub composition ===")
    print("By ruling type:", dict(type_counter))
    print("By chapter (top 10):", chapter_counter.most_common(10))
    print("By decade:", dict(sorted(decade_counter.items())))

    print("\n=== Centrality overlap (Jaccard@50) ===")
    print(f"  in_deg ∩ pagerank:    {len(by_in & by_pr)}/50")
    print(f"  in_deg ∩ betweenness: {len(by_in & by_bc)}/50")
    print(f"  pagerank ∩ betweenness: {len(by_pr & by_bc)}/50")

    print("\n=== Top 20 age-controlled (in_deg/year) ===")
    for r in age_rows[:20]:
        print(f"  {r['ruling_number']:10s}  {_s(r['ruling_type']):8s}  "
              f"yr={_s(r['year'])} ({r['age_years']}y old)  "
              f"in_deg={r['in_degree']:>3}  rate={r['in_deg_per_year']:>5.2f}/yr  "
              f"ch={_s(r['chapter'])}  {(r['subject'] or '')[:50]}")


if __name__ == "__main__":
    main()
