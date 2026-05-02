"""Tag rulings as 'doctrinal' (cross-chapter doctrinal reasoning) vs 'vanilla'.

Reproduces the union of three definitions surfaced in the graph analysis:

D1 — cites >= 3 distinct HTS sections in its bibliography (cross-section bridge)
D2 — member of a Leiden community (giant WCC) whose top-chapter purity < 0.30
D3 — subject mentions country-of-origin or essential-character keywords

Output:
    parallel_track/.cache/doctrinal_tags.json — {ruling_number: ["D1", "D2", ...]}

Used by eval to stratify retrieval results.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Make sibling parallel-track/ files and repo-root analysis/ importable
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

import igraph as ig
import leidenalg
import networkx as nx

from analysis.load import load_graph, load_rulings, references_only

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(__file__).resolve().parent / ".cache" / "doctrinal_tags.json"
CACHE.parent.mkdir(parents=True, exist_ok=True)


KEYWORD_PAT = re.compile(
    r"country of origin|substantial transformation|essential character|"
    r"GRI\s?3\s?\(?b\)?|set classification|put up for retail|composite good",
    re.I,
)


def compute_tags(*, refresh: bool = False) -> dict[str, list[str]]:
    if not refresh and CACHE.exists():
        return json.loads(CACHE.read_text())

    G_multi = load_graph()
    G_ref = references_only(G_multi)
    df = load_rulings()

    # ---- D1: cites >= 3 distinct HTS sections
    d1 = set()
    for u in G_ref.nodes():
        sections = set()
        for v in G_ref.successors(u):
            s = G_ref.nodes[v].get("section")
            if s:
                sections.add(s)
        if len(sections) >= 3:
            d1.add(u)

    # ---- D2: doctrinal community (giant WCC, low chapter purity)
    giant = max(nx.weakly_connected_components(G_ref), key=len)
    G_giant = G_ref.subgraph(giant).copy()
    nodes = list(G_giant.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    edges = [(idx[u], idx[v]) for u, v in G_giant.edges()]
    g_ig = ig.Graph(n=len(nodes), edges=edges, directed=False)
    g_ig.simplify(combine_edges="ignore")
    part = leidenalg.find_partition(g_ig, leidenalg.ModularityVertexPartition,
                                     seed=42, n_iterations=10)
    by_comm = defaultdict(list)
    for n, c in zip(nodes, part.membership):
        by_comm[c].append(n)

    d2 = set()
    for c, members in by_comm.items():
        if len(members) < 20:
            continue
        chs = Counter(G_giant.nodes[n].get("chapter") for n in members
                       if G_giant.nodes[n].get("chapter") is not None)
        if not chs:
            continue
        purity = chs.most_common(1)[0][1] / sum(chs.values())
        if purity < 0.30:
            d2.update(members)

    # ---- D3: subject keyword
    d3 = set(df[df["subject"].fillna("").str.contains(KEYWORD_PAT)]["ruling_number"])

    # Combine
    all_rulings = set(df["ruling_number"]) | d1 | d2 | d3
    tags: dict[str, list[str]] = {}
    for rn in all_rulings:
        flags = []
        if rn in d1:
            flags.append("D1")
        if rn in d2:
            flags.append("D2")
        if rn in d3:
            flags.append("D3")
        if flags:
            tags[rn] = flags

    CACHE.write_text(json.dumps(tags, indent=2, sort_keys=True))
    return tags


def is_doctrinal(rn: str, tags: dict[str, list[str]]) -> bool:
    return rn in tags and len(tags[rn]) > 0


if __name__ == "__main__":
    tags = compute_tags(refresh=True)
    print(f"Tagged {len(tags):,} rulings")
    counter = Counter()
    for flags in tags.values():
        counter.update(flags)
        if len(flags) > 1:
            counter["multi"] += 1
    print(f"By flag: {dict(counter)}")
    only = Counter()
    for flags in tags.values():
        if len(flags) == 1:
            only[flags[0]] += 1
    print(f"Only-D1: {only['D1']}, only-D2: {only['D2']}, only-D3: {only['D3']}")
