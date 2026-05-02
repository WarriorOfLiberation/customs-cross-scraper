"""Q6: Community detection.

Question: do citation communities map to HTS structure (sections / chapters)?
If YES: graph reconstructs HTSUS hierarchy without using HTSUS metadata.
If NO: communities encode something orthogonal (doctrines like
       essential-character, country-of-origin, etc.) — and we want to surface them.

Methods:
  - Louvain on undirected projection
  - Leiden on undirected projection (more rigorous than Louvain)
  - For each community: dominant section, dominant chapter, dominant decade

Output:
  outputs/tables/communities_summary.csv  per-community size, dominant attrs, purity
  outputs/tables/community_hts_ami.csv    AMI between partitions and HTS labels
  outputs/figures/community_chapter_heatmap.pdf
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import igraph as ig
import leidenalg
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score

from analysis.load import OUTPUTS, load_graph, references_only

TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"


def to_igraph_undirected(G_nx: nx.DiGraph) -> tuple[ig.Graph, list[str]]:
    """Convert NetworkX DiGraph → undirected igraph; return (graph, node_id_list)."""
    nodes = list(G_nx.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    edges = []
    for u, v in G_nx.edges():
        edges.append((idx[u], idx[v]))
    g = ig.Graph(n=len(nodes), edges=edges, directed=False)
    g.simplify(combine_edges="ignore")  # drop multiplicity from ref+rev pairs
    return g, nodes


def communities_summary(membership: list[int], nodes: list[str], G_nx: nx.DiGraph,
                        method: str) -> list[dict]:
    """For each community, compute size and dominant attributes."""
    by_comm: dict[int, list[str]] = {}
    for n, c in zip(nodes, membership):
        by_comm.setdefault(c, []).append(n)

    rows = []
    for c, members in sorted(by_comm.items(), key=lambda x: -len(x[1])):
        if len(members) < 5:
            continue
        sections = Counter(G_nx.nodes[n].get("section") for n in members
                           if G_nx.nodes[n].get("section"))
        chapters = Counter(G_nx.nodes[n].get("chapter") for n in members
                           if G_nx.nodes[n].get("chapter") is not None)
        decades = Counter(G_nx.nodes[n].get("decade") for n in members
                          if G_nx.nodes[n].get("decade"))
        types = Counter(G_nx.nodes[n].get("ruling_type") for n in members
                        if G_nx.nodes[n].get("ruling_type"))

        n_attributed = sum(sections.values())
        top_section = sections.most_common(1)[0] if sections else (None, 0)
        top_chapter = chapters.most_common(1)[0] if chapters else (None, 0)
        top_decade = decades.most_common(1)[0] if decades else (None, 0)
        top_type = types.most_common(1)[0] if types else (None, 0)

        # Sample 3 representative subjects from this community
        subj_samples = []
        for n in members[:50]:
            s = G_nx.nodes[n].get("subject")
            if s:
                subj_samples.append(s[:80])
            if len(subj_samples) >= 3:
                break

        rows.append({
            "method": method,
            "community_id": c,
            "size": len(members),
            "n_with_section": n_attributed,
            "top_section": top_section[0],
            "top_section_count": top_section[1],
            "section_purity": (round(top_section[1] / n_attributed, 3)
                               if n_attributed else 0),
            "top_chapter": top_chapter[0],
            "top_chapter_purity": (round(top_chapter[1] / n_attributed, 3)
                                   if n_attributed else 0),
            "top_decade": top_decade[0],
            "top_type": top_type[0],
            "sample_subject_1": subj_samples[0] if len(subj_samples) > 0 else "",
            "sample_subject_2": subj_samples[1] if len(subj_samples) > 1 else "",
            "sample_subject_3": subj_samples[2] if len(subj_samples) > 2 else "",
        })
    return rows


def main() -> None:
    G_multi = load_graph()
    G_ref = references_only(G_multi)

    # Restrict to giant WCC for community detection (singletons/tiny components
    # would each be their own community and dominate the count).
    giant = max(nx.weakly_connected_components(G_ref), key=len)
    G_giant = G_ref.subgraph(giant).copy()
    print(f"Giant WCC: {G_giant.number_of_nodes():,} nodes, "
          f"{G_giant.number_of_edges():,} edges")

    g_ig, nodes = to_igraph_undirected(G_giant)

    # Louvain via igraph (fast)
    print("Running Louvain (igraph)...")
    louvain_part = g_ig.community_multilevel()
    louvain_mem = louvain_part.membership
    print(f"  Louvain: {len(set(louvain_mem))} communities, "
          f"modularity={g_ig.modularity(louvain_mem):.4f}")

    # Leiden
    print("Running Leiden...")
    leiden_part = leidenalg.find_partition(g_ig, leidenalg.ModularityVertexPartition,
                                            seed=42, n_iterations=10)
    leiden_mem = leiden_part.membership
    print(f"  Leiden: {len(set(leiden_mem))} communities, "
          f"modularity={leiden_part.modularity:.4f}")

    # Build true labels (HTS section, HTS chapter) for AMI computation
    sections = []
    chapters = []
    for n in nodes:
        sections.append(G_giant.nodes[n].get("section") or "UNK")
        chapters.append(G_giant.nodes[n].get("chapter") or -1)

    # Filter to nodes that have a section attribute (otherwise AMI is meaningless)
    has_sec = [s != "UNK" for s in sections]
    has_ch = [c != -1 for c in chapters]

    def filter_lists(mem, true_labels, mask):
        return [m for m, k in zip(mem, mask) if k], [t for t, k in zip(true_labels, mask) if k]

    louvain_sec, true_sec = filter_lists(louvain_mem, sections, has_sec)
    louvain_ch, true_ch = filter_lists(louvain_mem, chapters, has_ch)
    leiden_sec, _ = filter_lists(leiden_mem, sections, has_sec)
    leiden_ch, _ = filter_lists(leiden_mem, chapters, has_ch)

    ami_rows = []
    for method, mem_sec, mem_ch, modularity in [
        ("louvain", louvain_sec, louvain_ch, g_ig.modularity(louvain_mem)),
        ("leiden", leiden_sec, leiden_ch, leiden_part.modularity),
    ]:
        ami_rows.append({
            "method": method,
            "n_communities": len(set(mem_sec)),
            "modularity": round(modularity, 4),
            "ami_vs_section": round(adjusted_mutual_info_score(true_sec, mem_sec), 4),
            "nmi_vs_section": round(normalized_mutual_info_score(true_sec, mem_sec), 4),
            "ami_vs_chapter": round(adjusted_mutual_info_score(true_ch, mem_ch), 4),
            "nmi_vs_chapter": round(normalized_mutual_info_score(true_ch, mem_ch), 4),
        })

    with open(TABLES / "community_hts_ami.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ami_rows[0].keys())
        w.writeheader()
        w.writerows(ami_rows)

    # Community summaries (Leiden as primary; Louvain for comparison)
    rows = (communities_summary(leiden_mem, nodes, G_giant, "leiden")
            + communities_summary(louvain_mem, nodes, G_giant, "louvain"))
    with open(TABLES / "communities_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # Heatmap: community × dominant chapter (for top-30 communities)
    leiden_rows = [r for r in rows if r["method"] == "leiden"][:30]
    chapters_seen = sorted(set(r["top_chapter"] for r in leiden_rows
                                if r["top_chapter"] is not None))
    M = np.zeros((len(leiden_rows), len(chapters_seen)))
    for i, r in enumerate(leiden_rows):
        # Compute full chapter distribution for this community
        members = [nodes[k] for k, m in enumerate(leiden_mem) if m == r["community_id"]]
        ch_counter = Counter(G_giant.nodes[n].get("chapter") for n in members
                              if G_giant.nodes[n].get("chapter") is not None)
        for j, ch in enumerate(chapters_seen):
            M[i, j] = ch_counter.get(ch, 0)
    # Normalize per row
    M_norm = M / M.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(M_norm, ax=ax, cmap="rocket_r",
                xticklabels=[f"ch{int(c)}" for c in chapters_seen],
                yticklabels=[f"C{r['community_id']} (n={r['size']})"
                             for r in leiden_rows],
                cbar_kws={"label": "fraction of community"})
    ax.set_xlabel("HTS chapter")
    ax.set_ylabel("Leiden community")
    ax.set_title(f"Top-30 Leiden communities × HTS chapter distribution\n"
                 f"AMI(community, chapter) = "
                 f"{ami_rows[1]['ami_vs_chapter']:.3f}")
    plt.tight_layout()
    plt.savefig(FIGURES / "community_chapter_heatmap.pdf")
    plt.savefig(FIGURES / "community_chapter_heatmap.png", dpi=150)
    plt.close()

    # Print summary
    print("\n=== Community vs HTS partition agreement ===")
    for r in ami_rows:
        print(f"  {r['method']:10s}  k={r['n_communities']:>3}  "
              f"Q={r['modularity']}  "
              f"AMI(section)={r['ami_vs_section']}  "
              f"AMI(chapter)={r['ami_vs_chapter']}")
    print()
    print("=== Top 15 Leiden communities ===")
    for r in [r for r in rows if r["method"] == "leiden"][:15]:
        print(f"  C{r['community_id']:>3}  n={r['size']:>4}  "
              f"top_section={r['top_section']:>5}({r['section_purity']})  "
              f"top_ch={r['top_chapter']!s:>5}  "
              f"decade={r['top_decade']!s:>5}  "
              f"type={r['top_type']:>6}  | {r['sample_subject_1'][:50]}")
    print()
    print("=== Communities with low chapter purity (potential 'doctrinal' clusters) ===")
    candidates = sorted([r for r in rows if r["method"] == "leiden" and r["size"] >= 20],
                        key=lambda r: r["top_chapter_purity"])[:8]
    for r in candidates:
        print(f"  C{r['community_id']:>3}  n={r['size']:>4}  "
              f"top_chapter={r['top_chapter']} ({r['top_chapter_purity']})  "
              f"section={r['top_section']}  | {r['sample_subject_1'][:60]}")


if __name__ == "__main__":
    main()
