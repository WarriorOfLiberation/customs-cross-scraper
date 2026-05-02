"""Q4: HTS homophily stratification.

Earlier the explore agent computed 69% same 2-digit chapter, 54% same 4-digit
heading. We want to:
  - confirm those numbers on the cleaned graph
  - extend to 6-digit subheading
  - compute the 22-section adjacency matrix (which sections cite which?)
  - identify cross-section bridge rulings (citations spanning ≥3 sections)
  - test homophily significance vs configuration-model null

Output:
  outputs/tables/homophily_stratified.csv  per-level same-X fractions
  outputs/tables/section_adjacency.csv     22x22 section→section edge counts
  outputs/tables/cross_section_bridges.csv top rulings whose citations span ≥3 sections
  outputs/figures/section_heatmap.pdf      log-scale heatmap of section adjacency
"""
from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from analysis.load import HTS_SECTIONS_ORDERED, OUTPUTS, load_graph, load_rulings, references_only

random.seed(42)
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"


def attr_for(G, n: str, key: str):
    return G.nodes[n].get(key)


def main() -> None:
    G_multi = load_graph()
    G_ref = references_only(G_multi)

    # -------------------------------------------------------------------
    # 1) Stratified homophily: 2/4/6-digit code level, plus section level
    # -------------------------------------------------------------------
    levels = [
        ("section", lambda n: attr_for(G_ref, n, "section")),
        ("chapter", lambda n: attr_for(G_ref, n, "chapter")),
        ("heading_4d", lambda n: attr_for(G_ref, n, "heading")),
        ("subheading_6d", lambda n: attr_for(G_ref, n, "subheading6")),
    ]

    rows = []
    for level_name, getter in levels:
        same = 0
        diff = 0
        missing = 0
        for u, v in G_ref.edges():
            uu, vv = getter(u), getter(v)
            if uu is None or vv is None:
                missing += 1
                continue
            if uu == vv:
                same += 1
            else:
                diff += 1
        total_attributed = same + diff
        rows.append({
            "level": level_name,
            "edges_attributed": total_attributed,
            "edges_missing": missing,
            "same": same,
            "different": diff,
            "frac_same": f"{same / total_attributed:.4f}" if total_attributed else "0",
        })

    with open(TABLES / "homophily_stratified.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # -------------------------------------------------------------------
    # 2) Significance vs configuration null: shuffle cited endpoints
    # -------------------------------------------------------------------
    null_rows = []
    for level_name, getter in levels:
        same_obs = 0
        attrs = []
        for u, v in G_ref.edges():
            uu, vv = getter(u), getter(v)
            if uu is None or vv is None:
                continue
            attrs.append((uu, vv))
            if uu == vv:
                same_obs += 1
        n_attr = len(attrs)
        if n_attr == 0:
            continue

        # Configuration null: shuffle the cited side, keeping the citing side fixed
        # — preserves out-degree and chapter distribution of citers
        cited_attrs = [v for _, v in attrs]
        same_null = []
        for trial in range(50):
            random.shuffle(cited_attrs)
            same_null.append(sum(1 for (cu, _), c in zip(attrs, cited_attrs) if cu == c))
        same_null_arr = np.array(same_null)
        z = (same_obs - same_null_arr.mean()) / (same_null_arr.std() + 1e-9)
        null_rows.append({
            "level": level_name,
            "same_obs": same_obs,
            "same_null_mean": f"{same_null_arr.mean():.1f}",
            "same_null_std": f"{same_null_arr.std():.1f}",
            "z_score": f"{z:.1f}",
            "frac_obs": f"{same_obs / n_attr:.4f}",
            "frac_null_mean": f"{same_null_arr.mean() / n_attr:.4f}",
        })

    with open(TABLES / "homophily_vs_null.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=null_rows[0].keys())
        w.writeheader()
        w.writerows(null_rows)

    # -------------------------------------------------------------------
    # 3) 22x22 section-to-section adjacency
    # -------------------------------------------------------------------
    sections = HTS_SECTIONS_ORDERED  # ['I', 'II', ...]
    section_idx = {s: i for i, s in enumerate(sections)}
    M = np.zeros((len(sections), len(sections)), dtype=int)
    for u, v in G_ref.edges():
        us = attr_for(G_ref, u, "section")
        vs = attr_for(G_ref, v, "section")
        if us in section_idx and vs in section_idx:
            M[section_idx[us], section_idx[vs]] += 1

    # CSV
    with open(TABLES / "section_adjacency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["citing_section"] + sections)
        for i, s in enumerate(sections):
            w.writerow([s] + list(M[i]))

    # Heatmap (log scale; mask zeros)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    M_disp = M.astype(float).copy()
    M_disp[M_disp == 0] = np.nan
    log_M = np.log10(M_disp)
    sns.heatmap(log_M, ax=ax, cmap="viridis",
                xticklabels=sections, yticklabels=sections,
                cbar_kws={"label": "log10(edge count)"},
                square=True, linewidths=0.3, linecolor="white")
    ax.set_xlabel("cited section")
    ax.set_ylabel("citing section")
    ax.set_title("HTS-section citation adjacency (references)\n"
                 f"diagonal mass = {np.trace(M):,} / {M.sum():,} edges "
                 f"({np.trace(M)/M.sum():.1%})")
    plt.tight_layout()
    plt.savefig(FIGURES / "section_heatmap.pdf")
    plt.savefig(FIGURES / "section_heatmap.png", dpi=150)
    plt.close()

    # -------------------------------------------------------------------
    # 4) Cross-section bridge rulings
    # -------------------------------------------------------------------
    # For each citing ruling, count distinct cited sections
    bridges = []
    for u in G_ref.nodes():
        cited_sections = set()
        for v in G_ref.successors(u):
            vs = attr_for(G_ref, v, "section")
            if vs:
                cited_sections.add(vs)
        if len(cited_sections) >= 3:
            bridges.append({
                "citing": u,
                "ruling_type": attr_for(G_ref, u, "ruling_type"),
                "year": attr_for(G_ref, u, "year"),
                "citing_section": attr_for(G_ref, u, "section"),
                "n_cited_sections": len(cited_sections),
                "cited_sections": "|".join(sorted(cited_sections)),
                "subject": (attr_for(G_ref, u, "subject") or "")[:120],
            })
    bridges.sort(key=lambda r: r["n_cited_sections"], reverse=True)

    with open(TABLES / "cross_section_bridges.csv", "w", newline="") as f:
        if bridges:
            w = csv.DictWriter(f, fieldnames=bridges[0].keys())
            w.writeheader()
            w.writerows(bridges)
        else:
            f.write("(no rulings cite across >= 3 distinct sections)\n")

    # -------------------------------------------------------------------
    # Print summary
    # -------------------------------------------------------------------
    print("=== Stratified homophily ===")
    for r in rows:
        print(f"  {r['level']:15s}  same={r['frac_same']}  "
              f"({r['same']:,}/{r['edges_attributed']:,}; "
              f"{r['edges_missing']:,} missing)")
    print()
    print("=== Homophily vs configuration null (z-score) ===")
    for r in null_rows:
        print(f"  {r['level']:15s}  obs={r['frac_obs']}  null={r['frac_null_mean']}  "
              f"z={r['z_score']}")
    print()
    print(f"=== Section adjacency: {np.trace(M):,} on diagonal "
          f"({np.trace(M)/M.sum():.1%} of {M.sum():,} attributed edges) ===")

    # Top 5 off-diagonal section pairs (which sections cite which most often?)
    off_diag_pairs = []
    for i, s_i in enumerate(sections):
        for j, s_j in enumerate(sections):
            if i != j and M[i, j] > 0:
                off_diag_pairs.append((s_i, s_j, M[i, j]))
    off_diag_pairs.sort(key=lambda x: x[2], reverse=True)
    print("Top 10 cross-section edges:")
    for s_i, s_j, c in off_diag_pairs[:10]:
        print(f"  {s_i:6s} → {s_j:6s}  count={c}")
    print()
    print(f"=== Cross-section bridge rulings (≥3 distinct cited sections): "
          f"{len(bridges)} ===")
    for r in bridges[:10]:
        print(f"  {r['citing']:10s} ({r['year']})  cites {r['n_cited_sections']} sections "
              f"[{r['cited_sections']}]: {r['subject'][:80]}")


if __name__ == "__main__":
    main()
