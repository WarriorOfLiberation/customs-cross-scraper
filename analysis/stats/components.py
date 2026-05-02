"""Q1 deep-dive: connected-component anatomy.

The overview revealed:
  - giant WCC is only 38% of nodes (5,334 / 14,052)
  - largest SCC is 3 nodes (a citation cycle exists?!)
  - most nodes are in tiny components

This script asks:
  - what's the WCC size distribution? Power-law? Clean break between giant and the rest?
  - what are the 3-node SCCs (the cycles)?
  - does adding revokes/modifies edges grow the giant component?
  - which ruling types / years dominate the giant component vs the periphery?

Output:
  outputs/tables/wcc_size_dist.csv  Histogram of WCC sizes
  outputs/tables/sccs_nontrivial.csv  Each non-singleton SCC enumerated
  outputs/tables/giant_vs_periphery.csv  Type/year breakdown of giant WCC vs not
  outputs/figures/wcc_size_dist.pdf  Log-log plot of WCC sizes
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from analysis.load import OUTPUTS, load_graph, load_rulings, references_only

TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"


def main() -> None:
    G_multi = load_graph()
    G_ref = references_only(G_multi)
    df = load_rulings()

    # ----- WCC size distribution -----
    wcc_sizes = sorted((len(c) for c in nx.weakly_connected_components(G_ref)),
                       reverse=True)
    counter = Counter(wcc_sizes)
    with open(TABLES / "wcc_size_dist.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["component_size", "count"])
        for size, count in sorted(counter.items()):
            w.writerow([size, count])

    # Log-log plot
    sizes_arr = np.array(sorted(set(wcc_sizes)))
    counts_arr = np.array([counter[s] for s in sizes_arr])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(sizes_arr, counts_arr, marker="o", linestyle="none",
              markersize=4, alpha=0.7, color="steelblue")
    ax.set_xlabel("Connected-component size")
    ax.set_ylabel("Number of components")
    ax.set_title(f"WCC size distribution (references only)\n"
                 f"giant = {wcc_sizes[0]:,} nodes; "
                 f"{sum(1 for s in wcc_sizes if s == 1):,} singletons")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES / "wcc_size_dist.pdf")
    plt.savefig(FIGURES / "wcc_size_dist.png", dpi=150)
    plt.close()

    # ----- Non-trivial SCCs -----
    sccs = [c for c in nx.strongly_connected_components(G_ref) if len(c) > 1]
    with open(TABLES / "sccs_nontrivial.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scc_id", "size", "members", "members_dates", "members_chapters"])
        for i, scc in enumerate(sccs):
            members = sorted(scc)
            dates = []
            chapters = []
            for m in members:
                d = G_ref.nodes[m].get("year")
                ch = G_ref.nodes[m].get("chapter")
                dates.append(str(d) if d else "?")
                chapters.append(str(ch) if ch else "?")
            w.writerow([i, len(scc), "|".join(members), "|".join(dates),
                        "|".join(chapters)])

    # ----- Effect of edge type on connectivity -----
    # Compare references-only vs references+revokes vs all-edges WCC structure.
    def gtype(label_filter):
        H = nx.DiGraph()
        H.add_nodes_from(G_multi.nodes())
        for u, v, d in G_multi.edges(data=True):
            if d["edge_label"] in label_filter:
                H.add_edge(u, v)
        return H

    H_ref = gtype({"references"})
    H_norm = gtype({"references", "revokes", "modifies"})
    H_all = gtype({"references", "revokes", "modifies", "revoked_by", "modified_by"})

    edge_effect = []
    for name, H in [("references_only", H_ref),
                    ("references+normative", H_norm),
                    ("all_edges", H_all)]:
        wccs = list(nx.weakly_connected_components(H))
        sizes = sorted((len(c) for c in wccs), reverse=True)
        edge_effect.append({
            "graph": name,
            "edges": H.number_of_edges(),
            "n_wcc": len(wccs),
            "giant_wcc": sizes[0] if sizes else 0,
            "giant_frac": sizes[0] / H.number_of_nodes() if sizes else 0,
            "singletons": sum(1 for s in sizes if s == 1),
        })
    with open(TABLES / "edge_type_connectivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["graph", "edges", "n_wcc", "giant_wcc",
                                          "giant_frac", "singletons"])
        w.writeheader()
        for row in edge_effect:
            row["giant_frac"] = f"{row['giant_frac']:.4f}"
            w.writerow(row)

    # ----- Giant WCC vs periphery: ruling-type and year breakdown -----
    giant = max(nx.weakly_connected_components(G_ref), key=len)
    df_keyed = df.set_index("ruling_number")
    in_giant = df_keyed.index.isin(giant)
    df_keyed["region"] = ["giant" if g else "periphery" for g in in_giant]

    breakdown = (df_keyed.groupby(["region", "ruling_type"]).size()
                 .unstack(fill_value=0))
    breakdown.to_csv(TABLES / "giant_vs_periphery_type.csv")

    year_breakdown = (df_keyed[df_keyed["year"].notna()]
                      .groupby(["region", "decade"]).size()
                      .unstack(fill_value=0))
    year_breakdown.to_csv(TABLES / "giant_vs_periphery_decade.csv")

    print("=== Edge-type connectivity effect ===")
    for row in edge_effect:
        print(f"  {row['graph']:25s}  edges={row['edges']:>6,}  "
              f"giant_wcc={row['giant_wcc']:>5,}  ({row['giant_frac']})  "
              f"singletons={row['singletons']:>6,}")
    print()
    print(f"=== Non-trivial SCCs: {len(sccs)} ===")
    for i, scc in enumerate(sccs[:10]):
        members = sorted(scc)
        print(f"  SCC {i}: {len(scc)} nodes, members = {members}")
    print()
    print(f"=== Giant WCC vs periphery (ruling_type) ===")
    print(breakdown.to_string())


if __name__ == "__main__":
    main()
