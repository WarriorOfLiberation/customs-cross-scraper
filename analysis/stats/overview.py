"""Q1: Graph topology overview.

What we want to know:
  - Size and density of the precedent graph.
  - Connected-component structure (giant component? bow-tie?).
  - Diameter and average shortest path on the giant component.
  - Clustering coefficient vs. random-graph nulls (Erdős-Rényi + configuration).

Output:
  outputs/tables/overview.csv      headline numbers (one column per metric)
  outputs/tables/components.csv    SCC and WCC size distributions (top 20)
  outputs/tables/bowtie.csv        bow-tie decomposition counts
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import networkx as nx

from analysis.load import OUTPUTS, load_graph, references_only

random.seed(42)

TABLES = OUTPUTS / "tables"


def bowtie_decomposition(G: nx.DiGraph) -> dict[str, int]:
    """Broder et al. 2000 bow-tie partition.

    Components:
      SCC      — largest strongly-connected component
      IN       — nodes that can reach SCC but aren't in it
      OUT      — nodes reachable from SCC but aren't in it
      TUBES    — IN→OUT bypass paths (excluding SCC)
      TENDRILS — dangling off IN or OUT
      DISCONNECTED — everything else
    """
    if G.number_of_edges() == 0:
        return {"SCC": 0, "IN": 0, "OUT": 0, "TUBES": 0, "TENDRILS": 0,
                "DISCONNECTED": G.number_of_nodes()}

    sccs = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
    scc = set(sccs[0]) if sccs else set()

    if not scc:
        return {"SCC": 0, "IN": 0, "OUT": 0, "TUBES": 0, "TENDRILS": 0,
                "DISCONNECTED": G.number_of_nodes()}

    # Pick any SCC member as the seed for reachability.
    seed = next(iter(scc))
    # OUT: reachable FROM the SCC (through any SCC member).
    reachable_from_scc = set(nx.descendants(G, seed)) | {seed}
    # IN: can reach the SCC (using reverse graph descendants from seed).
    Grev = G.reverse(copy=False)
    reaches_scc = set(nx.descendants(Grev, seed)) | {seed}
    in_set = reaches_scc - scc
    out_set = reachable_from_scc - scc

    # Tubes: in IN+OUT path but not SCC. Approximated as IN ∩ OUT minus SCC,
    # which for a "true" bow-tie should be empty; for our DAG-ish customs graph
    # we report it as a sanity number.
    tubes = (in_set & out_set)
    in_only = in_set - tubes
    out_only = out_set - tubes
    classified = scc | in_only | out_only | tubes

    # Tendrils: nodes connected to IN or OUT but not on a path through SCC.
    # We approximate: for each non-classified node, if it's in the same WCC as
    # any classified node, call it a tendril.
    remaining = set(G.nodes()) - classified
    if remaining:
        # Build undirected adjacency for WCC test, but only between remaining
        # nodes and the classified core; cheaper than a global WCC labeling.
        Gu = G.to_undirected(as_view=True)
        wcc_label: dict[str, int] = {}
        for i, comp in enumerate(nx.connected_components(Gu)):
            for n in comp:
                wcc_label[n] = i
        core_wccs = {wcc_label[n] for n in classified if n in wcc_label}
        tendrils = {n for n in remaining if wcc_label.get(n) in core_wccs}
        disconnected = remaining - tendrils
    else:
        tendrils = set()
        disconnected = set()

    return {
        "SCC": len(scc),
        "IN": len(in_only),
        "OUT": len(out_only),
        "TUBES": len(tubes),
        "TENDRILS": len(tendrils),
        "DISCONNECTED": len(disconnected),
    }


def approx_avg_shortest_path(G: nx.Graph, k: int = 200) -> float | None:
    """Sample k source nodes; average BFS distance to reachable targets."""
    nodes = list(G.nodes())
    if len(nodes) < 2:
        return None
    sample = random.sample(nodes, min(k, len(nodes)))
    total, count = 0.0, 0
    for src in sample:
        lengths = nx.single_source_shortest_path_length(G, src)
        for tgt, d in lengths.items():
            if tgt != src:
                total += d
                count += 1
    return total / count if count else None


def main() -> None:
    G_multi = load_graph()
    G_ref = references_only(G_multi)
    G_undir = G_ref.to_undirected()

    n = G_ref.number_of_nodes()
    m = G_ref.number_of_edges()
    density = nx.density(G_ref)

    # WCCs and SCCs
    wccs = sorted(nx.weakly_connected_components(G_ref), key=len, reverse=True)
    sccs = sorted(nx.strongly_connected_components(G_ref), key=len, reverse=True)
    giant_w = wccs[0] if wccs else set()
    giant_s = sccs[0] if sccs else set()

    # Largest SCC trivially has size 1 in a DAG; we report it for diagnostics.
    G_giant = G_ref.subgraph(giant_w).copy()

    # Clustering: undirected projection
    avg_clustering = nx.average_clustering(G_undir)
    transitivity = nx.transitivity(G_undir)  # global clustering

    # ER null: same n, m
    Ger = nx.gnm_random_graph(n, m, seed=42, directed=False)
    er_clust = nx.average_clustering(Ger)
    er_trans = nx.transitivity(Ger)

    # Configuration null: same degree sequence (undirected)
    deg_seq = [d for _, d in G_undir.degree()]
    Gconf = nx.configuration_model(deg_seq, seed=42)
    Gconf = nx.Graph(Gconf)  # remove parallel/self
    Gconf.remove_edges_from(nx.selfloop_edges(Gconf))
    conf_clust = nx.average_clustering(Gconf)
    conf_trans = nx.transitivity(Gconf)

    # Approx shortest path (giant WCC, undirected)
    G_giant_und = G_giant.to_undirected()
    avg_sp = approx_avg_shortest_path(G_giant_und, k=200)

    bow = bowtie_decomposition(G_ref)

    overview = {
        "nodes": n,
        "edges": m,
        "density": f"{density:.6f}",
        "n_wcc": len(wccs),
        "giant_wcc_size": len(giant_w),
        "giant_wcc_frac": f"{len(giant_w)/n:.4f}" if n else "0",
        "n_scc": len(sccs),
        "giant_scc_size": len(giant_s),
        "n_singleton_scc": sum(1 for s in sccs if len(s) == 1),
        "avg_clustering_obs": f"{avg_clustering:.4f}",
        "avg_clustering_er":  f"{er_clust:.4f}",
        "avg_clustering_conf": f"{conf_clust:.4f}",
        "transitivity_obs": f"{transitivity:.4f}",
        "transitivity_er": f"{er_trans:.4f}",
        "transitivity_conf": f"{conf_trans:.4f}",
        "avg_shortest_path_giant_approx_k200": f"{avg_sp:.3f}" if avg_sp else "n/a",
    }

    out_path = TABLES / "overview.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k_, v in overview.items():
            w.writerow([k_, v])

    # Component size distributions (top 20)
    with open(TABLES / "components.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["component_kind", "rank", "size"])
        for i, c in enumerate(wccs[:20]):
            w.writerow(["wcc", i + 1, len(c)])
        for i, c in enumerate(sccs[:20]):
            w.writerow(["scc", i + 1, len(c)])

    # Bow-tie
    with open(TABLES / "bowtie.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["partition", "count", "fraction"])
        total = sum(bow.values())
        for k_, v in bow.items():
            w.writerow([k_, v, f"{v/total:.4f}" if total else "0"])

    print(f"Wrote {out_path}")
    print(f"Wrote {TABLES / 'components.csv'}")
    print(f"Wrote {TABLES / 'bowtie.csv'}")
    print()
    print("=== Overview ===")
    for k_, v in overview.items():
        print(f"  {k_}: {v}")
    print()
    print("=== Bow-tie ===")
    for k_, v in bow.items():
        print(f"  {k_}: {v}")


if __name__ == "__main__":
    main()
