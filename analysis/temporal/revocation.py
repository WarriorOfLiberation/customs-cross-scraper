"""Q8: Revocation cascades and 'active law' frontier.

Questions:
  - What's the half-life of a CBP ruling, by chapter and decade?
  - When ruling A revokes B, do citers of B redirect to A? (Citation redirection.)
  - What fraction of rulings are 'active law' (not revoked or modified)?
  - Cascade chains: A revokes B, A is later revoked by C — visualize.

Output:
  outputs/tables/revocation_halflife.csv  half-life by chapter (top 10 chapters)
  outputs/tables/citation_redirect.csv    fraction of B's citers that also cite A
  outputs/tables/active_law.csv           active fraction by year
  outputs/tables/revocation_chains.csv    chains of length ≥ 2
  outputs/figures/revocation_halflife.pdf
  outputs/figures/active_law_frontier.pdf
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from analysis.load import OUTPUTS, load_graph

TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"


def main() -> None:
    G = load_graph()

    # ---- Build revocation/modification subgraphs
    # revokes / modifies edges go citing→cited where citing supersedes cited.
    # For the half-life we want pairs (cited, citing) with both years.
    super_edges: list[tuple[str, str, str, int, int]] = []  # (citing, cited, label, citing_year, cited_year)
    for u, v, d in G.edges(data=True):
        lbl = d["edge_label"]
        if lbl in ("revokes", "modifies"):
            cy = G.nodes[u].get("year")
            vy = G.nodes[v].get("year")
            if cy and vy:
                try:
                    super_edges.append((u, v, lbl, int(cy), int(vy)))
                except (ValueError, TypeError):
                    pass

    # ---- Half-life by chapter
    age_gaps = [cy - vy for u, v, lbl, cy, vy in super_edges if cy >= vy]
    by_chapter = defaultdict(list)
    for u, v, lbl, cy, vy in super_edges:
        if cy < vy:
            continue
        ch = G.nodes[v].get("chapter")
        if ch is not None:
            by_chapter[int(ch)].append(cy - vy)

    chapter_rows = []
    for ch in sorted(by_chapter, key=lambda c: -len(by_chapter[c])):
        gaps = by_chapter[ch]
        if len(gaps) < 5:
            continue
        chapter_rows.append({
            "chapter": ch,
            "n_supersessions": len(gaps),
            "median_years": int(np.median(gaps)),
            "mean_years": round(np.mean(gaps), 2),
            "min_years": min(gaps),
            "max_years": max(gaps),
        })
    with open(TABLES / "revocation_halflife.csv", "w", newline="") as f:
        if chapter_rows:
            w = csv.DictWriter(f, fieldnames=chapter_rows[0].keys())
            w.writeheader()
            w.writerows(chapter_rows)

    # Half-life histogram + median by decade of original ruling
    by_decade = defaultdict(list)
    for u, v, lbl, cy, vy in super_edges:
        if cy < vy:
            continue
        d = (vy // 10) * 10
        by_decade[d].append(cy - vy)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(age_gaps, bins=30, color="steelblue", edgecolor="white")
    ax.axvline(np.median(age_gaps), color="crimson", linestyle="--",
               label=f"median = {int(np.median(age_gaps))} years")
    ax.set_xlabel("Years between original ruling and superseder")
    ax.set_ylabel("Count")
    ax.set_title(f"Supersession latency (revokes + modifies, n={len(age_gaps):,})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "revocation_halflife.pdf")
    plt.savefig(FIGURES / "revocation_halflife.png", dpi=150)
    plt.close()

    # ---- Citation redirection: when A revokes B, do citers of B also cite A?
    redirect_rows = []
    # Build "rulings that cite X" lookup using `references` edges only
    cited_by = defaultdict(set)
    for u, v, d in G.edges(data=True):
        if d["edge_label"] == "references":
            cited_by[v].add(u)

    redirect_examples = []
    for u, v, lbl, cy, vy in super_edges:
        if cy < vy:
            continue
        # u = superseder, v = superseded
        v_citers = cited_by.get(v, set())
        u_citers = cited_by.get(u, set())
        # Among the rulings that cite v, how many ALSO cite u?
        overlap = v_citers & u_citers
        if len(v_citers) >= 3:
            redirect_examples.append({
                "superseder": u,
                "superseded": v,
                "label": lbl,
                "v_citers": len(v_citers),
                "u_citers": len(u_citers),
                "overlap": len(overlap),
                "redirect_rate": (round(len(overlap) / len(v_citers), 3)
                                  if v_citers else 0),
            })
    redirect_examples.sort(key=lambda r: -r["v_citers"])
    with open(TABLES / "citation_redirect.csv", "w", newline="") as f:
        if redirect_examples:
            w = csv.DictWriter(f, fieldnames=redirect_examples[0].keys())
            w.writeheader()
            w.writerows(redirect_examples[:200])

    # Aggregate redirect statistic across all supersessions with v_citers >= 1
    valid = [r for r in redirect_examples if r["v_citers"] >= 1]
    redirect_overall = {
        "n_supersessions_examined": len(valid),
        "median_v_citers": int(np.median([r["v_citers"] for r in valid])) if valid else 0,
        "mean_redirect_rate": round(np.mean([r["redirect_rate"] for r in valid]), 4) if valid else 0,
        "fully_redirect_count": sum(1 for r in valid if r["redirect_rate"] == 1.0),
        "no_redirect_count": sum(1 for r in valid if r["redirect_rate"] == 0.0),
    }
    print("=== Citation redirection summary ===")
    for k, val in redirect_overall.items():
        print(f"  {k}: {val}")

    # ---- Active-law frontier
    revoked = set()
    for u, v, lbl, cy, vy in super_edges:
        if lbl == "revokes":
            revoked.add(v)
    modified = set()
    for u, v, lbl, cy, vy in super_edges:
        if lbl == "modifies":
            modified.add(v)
    # Per year, count active = issued by year minus revoked-by-year
    issued_by_year = Counter()
    revoked_by_year = Counter()
    modified_by_year = Counter()
    for n in G.nodes():
        y = G.nodes[n].get("year")
        if y:
            try:
                issued_by_year[int(y)] += 1
            except (ValueError, TypeError):
                pass
    for u, v, lbl, cy, vy in super_edges:
        if lbl == "revokes":
            revoked_by_year[cy] += 1
        elif lbl == "modifies":
            modified_by_year[cy] += 1

    years = sorted(issued_by_year)
    active_rows = []
    cum_issued = 0
    cum_revoked = 0
    cum_modified = 0
    for y in years:
        cum_issued += issued_by_year[y]
        cum_revoked += revoked_by_year.get(y, 0)
        cum_modified += modified_by_year.get(y, 0)
        active_rows.append({
            "year": y,
            "cum_issued": cum_issued,
            "cum_revoked": cum_revoked,
            "cum_modified": cum_modified,
            "active_estimate": cum_issued - cum_revoked,
            "fraction_active": (round((cum_issued - cum_revoked) / cum_issued, 4)
                                if cum_issued else 0),
        })
    with open(TABLES / "active_law.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=active_rows[0].keys())
        w.writeheader()
        w.writerows(active_rows)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ys = [r["year"] for r in active_rows]
    issued = [r["cum_issued"] for r in active_rows]
    revoked_cum = [r["cum_revoked"] for r in active_rows]
    modified_cum = [r["cum_modified"] for r in active_rows]
    active = [r["active_estimate"] for r in active_rows]
    ax.fill_between(ys, 0, active, color="seagreen", alpha=0.7, label="active (issued − revoked)")
    ax.plot(ys, issued, color="steelblue", label="cumulative issued")
    ax.plot(ys, revoked_cum, color="crimson", label="cumulative revoked")
    ax.plot(ys, modified_cum, color="orange", label="cumulative modified")
    ax.set_xlabel("Year")
    ax.set_ylabel("Rulings (cumulative)")
    ax.set_title("Active-law frontier: issued vs revoked")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES / "active_law_frontier.pdf")
    plt.savefig(FIGURES / "active_law_frontier.png", dpi=150)
    plt.close()

    # ---- Revocation chains (A revokes B, X revokes A)
    # Build the supersession DiGraph
    R = nx.DiGraph()
    for u, v, lbl, cy, vy in super_edges:
        if lbl in ("revokes", "modifies"):
            R.add_edge(u, v, label=lbl)
    # Find paths of length ≥ 2 (X → A → B) — meaning B was revoked/modified by A,
    # and A was later itself revoked/modified by X
    chains = []
    for x in R.nodes():
        for a in R.successors(x):
            for b in R.successors(a):
                chains.append((x, a, b))
    with open(TABLES / "revocation_chains.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["X_supersedes", "A_supersedes", "B_origin",
                    "X_year", "A_year", "B_year"])
        for x, a, b in chains[:200]:
            w.writerow([x, a, b,
                        G.nodes[x].get("year"), G.nodes[a].get("year"),
                        G.nodes[b].get("year")])

    # Print summary
    print()
    print("=== Half-life by chapter (top 10 by n_supersessions) ===")
    for r in chapter_rows[:10]:
        print(f"  ch{r['chapter']:>3}  n={r['n_supersessions']:>4}  "
              f"median={r['median_years']}y  mean={r['mean_years']}y")
    print()
    print(f"=== Aggregate half-life ===")
    print(f"  median: {int(np.median(age_gaps))} years")
    print(f"  mean:   {np.mean(age_gaps):.2f} years")
    print(f"  q25:    {int(np.quantile(age_gaps, 0.25))} years")
    print(f"  q75:    {int(np.quantile(age_gaps, 0.75))} years")
    print()
    print(f"=== Active law (final year) ===")
    print(f"  cum_issued:  {active_rows[-1]['cum_issued']:,}")
    print(f"  cum_revoked: {active_rows[-1]['cum_revoked']:,} "
          f"({active_rows[-1]['cum_revoked']/active_rows[-1]['cum_issued']:.2%})")
    print(f"  cum_modified: {active_rows[-1]['cum_modified']:,}")
    print(f"  fraction active: {active_rows[-1]['fraction_active']}")
    print()
    print(f"=== Revocation chains (length ≥ 2) ===")
    print(f"  Found {len(chains)} chains")
    for x, a, b in chains[:10]:
        print(f"  {x} ({G.nodes[x].get('year')}) → {a} ({G.nodes[a].get('year')}) "
              f"→ {b} ({G.nodes[b].get('year')})")


if __name__ == "__main__":
    main()
