"""Q10: Ruling ↔ HTSUS-subheading bipartite projection.

Each ruling classifies one or more products under HTSUS subheadings (the
`tariffs_json` array). This forms a bipartite graph: rulings on one side,
subheadings on the other.

We study:
  - The subheading-subheading projection: subheadings co-classified together
    on the same ruling. Reveals which classifications are commonly bundled
    (multi-product rulings, set-classification rulings).
  - Subheading hubs: which subheadings get the most rulings? Probably
    composite/residual provisions like 3924.90.55, 6307.90, 9019.10.20.

Output:
  outputs/tables/subheading_top.csv         most-classified subheadings
  outputs/tables/subheading_pairs_top.csv   most co-classified pairs
  outputs/figures/subheading_pair_network.pdf  network of top co-classified pairs
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from analysis.load import OUTPUTS, load_rulings

TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"


def main() -> None:
    df = load_rulings()
    df_ok = df[df["fetched_ok"]]

    # Sub-heading frequency
    sh_counter = Counter()
    multi_product = 0
    for tariffs in df_ok["tariffs"]:
        if len(tariffs) > 1:
            multi_product += 1
        for t in tariffs:
            digits = "".join(c for c in t if c.isdigit())
            if len(digits) >= 6:
                sh_counter[digits[:8] if len(digits) >= 8 else digits[:6]] += 1

    print(f"Rulings examined: {len(df_ok):,}")
    print(f"Multi-product rulings: {multi_product:,} ({multi_product/len(df_ok):.2%})")
    print(f"Distinct subheadings: {len(sh_counter):,}")

    top_sh = sh_counter.most_common(50)
    with open(TABLES / "subheading_top.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subheading_8d_or_6d", "ruling_count"])
        for sh, c in top_sh:
            w.writerow([sh, c])

    # Subheading-subheading co-classification
    pair_counter = Counter()
    for tariffs in df_ok["tariffs"]:
        if len(tariffs) < 2:
            continue
        # Convert to canonical 6-digit (international) forms for cross-product comparison
        digs = []
        for t in tariffs:
            d = "".join(c for c in t if c.isdigit())
            if len(d) >= 6:
                digs.append(d[:6])
        for a, b in combinations(sorted(set(digs)), 2):
            pair_counter[(a, b)] += 1

    top_pairs = pair_counter.most_common(100)
    with open(TABLES / "subheading_pairs_top.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sh_a_6d", "sh_b_6d", "co_classification_count"])
        for (a, b), c in top_pairs:
            w.writerow([a, b, c])

    # Network plot of top-50 pairs
    G = nx.Graph()
    for (a, b), c in pair_counter.most_common(50):
        G.add_edge(a, b, weight=c)

    if len(G.nodes()) > 0:
        # Color by chapter (first 2 digits)
        chapters = list(set(n[:2] for n in G.nodes()))
        cmap_colors = plt.cm.tab20.colors + plt.cm.Set3.colors
        node_colors = [cmap_colors[chapters.index(n[:2]) % len(cmap_colors)]
                       for n in G.nodes()]
        node_sizes = [50 + sh_counter.get(n + "00", sh_counter.get(n, 1)) * 3
                      for n in G.nodes()]

        fig, ax = plt.subplots(figsize=(9, 7))
        pos = nx.spring_layout(G, k=2.0, seed=42)
        edge_widths = [d["weight"] / 2 for _, _, d in G.edges(data=True)]
        nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                                alpha=0.5, edge_color="gray")
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                                node_color=node_colors, alpha=0.85)
        labels = {n: f"{n[:4]}.{n[4:6]}" for n in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=8)
        ax.set_title(f"Co-classified subheading pairs (top 50 pairs)\n"
                     f"node size ∝ ruling count; node color = HTS chapter")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(FIGURES / "subheading_pair_network.pdf")
        plt.savefig(FIGURES / "subheading_pair_network.png", dpi=150)
        plt.close()

    print()
    print("=== Top 20 subheadings (by ruling count) ===")
    for sh, c in top_sh[:20]:
        print(f"  {sh:>8s}  n={c:>4}")
    print()
    print("=== Top 20 co-classified subheading pairs ===")
    for (a, b), c in top_pairs[:20]:
        print(f"  {a} & {b}  ×{c}")


if __name__ == "__main__":
    main()
