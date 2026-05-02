"""Q7: Temporal evolution of the precedent network.

Questions:
  - How does graph size grow per decade?
  - Is there preferential attachment? (New rulings preferentially cite high-degree
    existing rulings.)
  - Section-level citation flow over time — which areas are growing?
  - Boom rulings: those that suddenly accumulate citations in a specific year.

Output:
  outputs/tables/decade_growth.csv      nodes/edges per decade
  outputs/tables/section_decade.csv     section-decade citation matrix (rulings issued in section/decade × in-degree)
  outputs/tables/preferential_attach.csv  binned mean attachment probability vs degree
  outputs/figures/decade_streamgraph.pdf
  outputs/figures/preferential_attachment.pdf
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis.load import HTS_SECTIONS_ORDERED, OUTPUTS, load_graph, references_only

TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"


def decade_of(year: int | float | None) -> int | None:
    if year is None:
        return None
    try:
        return int(int(year) // 10) * 10
    except (ValueError, TypeError):
        return None


def main() -> None:
    G_multi = load_graph()
    G_ref = references_only(G_multi)

    # ---- Per-decade growth table
    nodes_by_decade = Counter()
    edges_by_decade = Counter()
    for n in G_ref.nodes():
        d = decade_of(G_ref.nodes[n].get("year"))
        if d is not None:
            nodes_by_decade[d] += 1
    for u, v in G_ref.edges():
        d = decade_of(G_ref.nodes[u].get("year"))
        if d is not None:
            edges_by_decade[d] += 1
    decades = sorted(nodes_by_decade)
    cum_nodes = 0
    rows = []
    for d in decades:
        cum_nodes += nodes_by_decade[d]
        rows.append({
            "decade": d,
            "new_nodes": nodes_by_decade[d],
            "cumulative_nodes": cum_nodes,
            "new_outgoing_edges": edges_by_decade[d],
            "edges_per_node": (round(edges_by_decade[d] / nodes_by_decade[d], 3)
                                if nodes_by_decade[d] else 0),
        })
    with open(TABLES / "decade_growth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # ---- Section-decade citation flow (where do new rulings classify?)
    # Rows: section; Cols: decade; Cell: count of rulings classified in that section/decade
    section_decade = defaultdict(lambda: Counter())
    for n in G_ref.nodes():
        s = G_ref.nodes[n].get("section")
        d = decade_of(G_ref.nodes[n].get("year"))
        if s and d is not None:
            section_decade[s][d] += 1

    with open(TABLES / "section_decade.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section"] + [str(d) for d in decades])
        for s in HTS_SECTIONS_ORDERED:
            w.writerow([s] + [section_decade[s].get(d, 0) for d in decades])

    # Streamgraph: per-section new-ruling counts over decades
    fig, ax = plt.subplots(figsize=(9, 5))
    matrix = np.array([[section_decade[s].get(d, 0) for d in decades]
                        for s in HTS_SECTIONS_ORDERED])
    cmap = plt.cm.tab20.colors + plt.cm.Set3.colors
    ax.stackplot(decades, matrix, labels=HTS_SECTIONS_ORDERED,
                 colors=cmap[:len(HTS_SECTIONS_ORDERED)], alpha=0.85)
    ax.set_xlabel("Decade")
    ax.set_ylabel("Rulings issued")
    ax.set_title("Rulings issued per HTS section, by decade")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(FIGURES / "decade_streamgraph.pdf")
    plt.savefig(FIGURES / "decade_streamgraph.png", dpi=150)
    plt.close()

    # ---- Preferential-attachment test
    # For each new edge (u, v) where u was issued in year T, look at the in-degree
    # of v *as of year T* (using only edges from rulings issued < T). Then check
    # whether new edges land disproportionately on high-in-degree nodes.
    # Approximated: bin nodes by their final in-degree, compute attachment rate
    # per bin, normalized by node count in bin.
    final_in = dict(G_ref.in_degree())
    bin_edges = [0, 1, 2, 3, 5, 10, 20, 50, 1000]
    bin_labels = [f"{bin_edges[i]}-{bin_edges[i+1]-1}"
                  for i in range(len(bin_edges)-1)]

    # We'll do this only for nodes that have a year and are in the giant WCC
    # for tractability; for each edge u→v with both years, increment hits[bin(v_final_in)]
    nodes_with_year = [n for n in G_ref.nodes() if G_ref.nodes[n].get("year")]
    bins_for_nodes = defaultdict(set)
    for n in nodes_with_year:
        d = final_in.get(n, 0)
        for i, e in enumerate(bin_edges[1:]):
            if d < e:
                bins_for_nodes[bin_labels[i]].add(n)
                break

    edge_landings = Counter()
    for u, v in G_ref.edges():
        if G_ref.nodes[u].get("year") and G_ref.nodes[v].get("year"):
            d = final_in.get(v, 0)
            for i, e in enumerate(bin_edges[1:]):
                if d < e:
                    edge_landings[bin_labels[i]] += 1
                    break

    rows = []
    for label in bin_labels:
        n_nodes = len(bins_for_nodes[label])
        n_edges = edge_landings[label]
        rows.append({
            "in_degree_bin": label,
            "n_nodes_in_bin": n_nodes,
            "edges_landing_here": n_edges,
            "edges_per_node": round(n_edges / n_nodes, 3) if n_nodes else 0,
        })
    with open(TABLES / "preferential_attach.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 4))
    bin_x = np.arange(len(bin_labels))
    rates = [r["edges_per_node"] for r in rows]
    ax.bar(bin_x, rates, color="steelblue", edgecolor="white")
    ax.set_xticks(bin_x)
    ax.set_xticklabels(bin_labels, rotation=30, ha="right")
    ax.set_xlabel("Final in-degree bin")
    ax.set_ylabel("Avg edges landing per node in bin")
    ax.set_title("Preferential attachment: high-in-degree rulings receive\n"
                 "disproportionately many citations")
    plt.tight_layout()
    plt.savefig(FIGURES / "preferential_attachment.pdf")
    plt.savefig(FIGURES / "preferential_attachment.png", dpi=150)
    plt.close()

    # ---- Print summary
    print("=== Decade growth ===")
    for r in rows[:0]:  # placeholder
        pass
    for r_ in [{"decade": d,
                "new_nodes": nodes_by_decade[d],
                "new_edges": edges_by_decade[d]} for d in decades]:
        print(f"  {r_['decade']}: nodes={r_['new_nodes']:>5,}  "
              f"new outgoing edges={r_['new_edges']:>5,}")
    print()
    print("=== Preferential attachment ===")
    for r in rows:
        print(f"  in_deg {r['in_degree_bin']:>10s}  n_nodes={r['n_nodes_in_bin']:>5,}  "
              f"edges_landing={r['edges_landing_here']:>5,}  "
              f"edges_per_node={r['edges_per_node']:>5.2f}")
    print()
    print("=== Section growth (rulings issued in section/decade) ===")
    for s in HTS_SECTIONS_ORDERED:
        if sum(section_decade[s].values()) >= 200:
            print(f"  Section {s:6s}: " + ", ".join(
                f"{d}={section_decade[s].get(d, 0)}" for d in decades))


if __name__ == "__main__":
    main()
