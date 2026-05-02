"""Interactive HTML + Gephi GEXF exports for browsing the precedent graph.

Two outputs:
  1. outputs/interactive/precedent_giant.html  — pyvis interactive HTML of the
     giant WCC. Nodes colored by HTS section; size by in-degree; tooltip shows
     ruling number + year + subject. Open in a browser to drag, zoom, search.
  2. outputs/gexf/precedent_giant.gexf — Gephi-importable. Use Gephi for
     publication-quality network layouts.

For full 11K-node graph use --full flag (slower load in browser).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
from pyvis.network import Network

from analysis.load import HTS_SECTIONS_ORDERED, OUTPUTS, load_graph, references_only

INTERACTIVE = OUTPUTS / "interactive"
GEXF = OUTPUTS / "gexf"

# Distinct color palette for 22 sections
SECTION_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
    "#393b79", "#637939",
]
SECTION_COLOR_MAP = {s: SECTION_COLORS[i % len(SECTION_COLORS)]
                     for i, s in enumerate(HTS_SECTIONS_ORDERED)}


def export(G: nx.DiGraph, suffix: str) -> None:
    # Compute in-degree for sizing
    in_deg = dict(G.in_degree())

    # ---- pyvis interactive HTML
    net = Network(height="900px", width="100%", directed=True,
                  bgcolor="#0d1117", font_color="#f8f8f2",
                  notebook=False, cdn_resources="remote")
    net.barnes_hut(gravity=-3000, central_gravity=0.1, spring_length=120)

    for n in G.nodes():
        attrs = G.nodes[n]
        size = 5 + min(40, in_deg.get(n, 0) * 1.5)
        section = attrs.get("section") or "?"
        color = SECTION_COLOR_MAP.get(section, "#888888")
        year = attrs.get("year")
        chapter = attrs.get("chapter")
        rtype = attrs.get("ruling_type")
        subject = (attrs.get("subject") or "")[:200].replace('"', "'")
        title = (f"<b>{n}</b><br>"
                 f"section: {section}<br>"
                 f"chapter: {chapter}<br>"
                 f"year: {int(year) if year else '?'}<br>"
                 f"type: {rtype}<br>"
                 f"in_deg: {in_deg.get(n, 0)}<br>"
                 f"<i>{subject}</i>")
        net.add_node(n, label=n, title=title, color=color, size=size)

    for u, v in G.edges():
        net.add_edge(u, v, color="#444444", width=0.5)

    out_html = INTERACTIVE / f"precedent_{suffix}.html"
    net.save_graph(str(out_html))
    print(f"Wrote {out_html}")

    # ---- GEXF for Gephi
    out_gexf = GEXF / f"precedent_{suffix}.gexf"
    # Strip None-valued attributes (GEXF can't serialize None)
    H = nx.DiGraph()
    for n in G.nodes():
        attrs = {}
        for k, v in G.nodes[n].items():
            if v is not None and k != "tariffs":
                attrs[k] = str(v) if not isinstance(v, (int, float, str, bool)) else v
        H.add_node(n, **attrs)
    for u, v in G.edges():
        H.add_edge(u, v)
    nx.write_gexf(H, out_gexf)
    print(f"Wrote {out_gexf}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="Export full graph (slower in browser).")
    args = ap.parse_args()

    G_multi = load_graph()
    G_ref = references_only(G_multi)

    # Default: largest WCC only (5,334 nodes)
    if not args.full:
        giant = max(nx.weakly_connected_components(G_ref), key=len)
        G_export = G_ref.subgraph(giant).copy()
        suffix = "giant"
    else:
        G_export = G_ref
        suffix = "full"

    print(f"Exporting graph with {G_export.number_of_nodes():,} nodes, "
          f"{G_export.number_of_edges():,} edges...")
    export(G_export, suffix)


if __name__ == "__main__":
    main()
