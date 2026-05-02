"""Single source of truth for loading the CROSS precedent graph + ruling metadata.

Every analysis script imports `load_graph()` and `load_rulings()` from here so we
all see the same nodes, edges, and derived attributes (HTS chapter/section, era,
ruling type).

Usage:
    from analysis.load import load_graph, load_rulings, OUTPUTS

    G = load_graph()                       # NetworkX DiGraph, edges typed
    df = load_rulings()                    # pandas DataFrame, one row per ruling
    G.nodes['H336180']['hts_chapter']      # Per-node attributes from df merged in
"""
from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path
from typing import Optional

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "index.sqlite"
OUTPUTS = Path(__file__).resolve().parent / "outputs"
CACHE_DIR = OUTPUTS / ".cache"

for sub in ("figures", "tables", "interactive", "gexf", ".cache"):
    (OUTPUTS / sub).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# HTSUS structure helpers
# ---------------------------------------------------------------------------

# (section roman, chapter range inclusive)
_HTS_SECTIONS: list[tuple[str, range]] = [
    ("I",     range(1, 6)),     # Live animals; animal products
    ("II",    range(6, 15)),    # Vegetable products
    ("III",   range(15, 16)),   # Fats and oils
    ("IV",    range(16, 25)),   # Prepared foodstuffs; beverages; tobacco
    ("V",     range(25, 28)),   # Mineral products
    ("VI",    range(28, 39)),   # Chemicals
    ("VII",   range(39, 41)),   # Plastics; rubber
    ("VIII",  range(41, 44)),   # Hides; leather; furskins
    ("IX",    range(44, 47)),   # Wood; cork; basketwork
    ("X",     range(47, 50)),   # Pulp; paper; printed
    ("XI",    range(50, 64)),   # Textiles and articles
    ("XII",   range(64, 68)),   # Footwear; headgear; umbrellas
    ("XIII",  range(68, 71)),   # Stone; cement; ceramic; glass
    ("XIV",   range(71, 72)),   # Pearls; precious stones; metals
    ("XV",    range(72, 84)),   # Base metals
    ("XVI",   range(84, 86)),   # Machinery; electrical equipment
    ("XVII",  range(86, 90)),   # Vehicles; aircraft; vessels
    ("XVIII", range(90, 93)),   # Optical; medical; precision instruments
    ("XIX",   range(93, 94)),   # Arms and ammunition
    ("XX",    range(94, 97)),   # Misc manufactured articles
    ("XXI",   range(97, 98)),   # Works of art; antiques
    ("XXII",  range(98, 100)),  # Special classification provisions
]
_CHAPTER_TO_SECTION: dict[int, str] = {
    ch: roman for roman, rng in _HTS_SECTIONS for ch in rng
}
HTS_SECTIONS_ORDERED: list[str] = [roman for roman, _ in _HTS_SECTIONS]


def chapter_to_section(chapter: int | str | None) -> Optional[str]:
    """Map 2-digit HTS chapter to Roman-numeral section."""
    if chapter is None:
        return None
    try:
        c = int(chapter)
    except (ValueError, TypeError):
        return None
    return _CHAPTER_TO_SECTION.get(c)


def parse_tariffs(tariffs_json: str | None) -> list[str]:
    if not tariffs_json:
        return []
    try:
        v = json.loads(tariffs_json)
        return [str(t) for t in v] if isinstance(v, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def primary_chapter(tariffs: list[str]) -> Optional[int]:
    """First two digits of the first tariff in the array."""
    for t in tariffs:
        s = "".join(ch for ch in t if ch.isdigit())
        if len(s) >= 2:
            try:
                return int(s[:2])
            except ValueError:
                continue
    return None


def primary_heading(tariffs: list[str]) -> Optional[str]:
    """First four digits of the first tariff (e.g. '6702' from '6702.90.3500')."""
    for t in tariffs:
        s = "".join(ch for ch in t if ch.isdigit())
        if len(s) >= 4:
            return s[:4]
    return None


def primary_subheading6(tariffs: list[str]) -> Optional[str]:
    for t in tariffs:
        s = "".join(ch for ch in t if ch.isdigit())
        if len(s) >= 6:
            return s[:6]
    return None


def parse_year(ruling_date: str | None) -> Optional[int]:
    if not ruling_date:
        return None
    try:
        y = int(ruling_date[:4])
    except (ValueError, TypeError):
        return None
    if y < 1980 or y > 2030:  # filter '0001' default-date entries
        return None
    return y


def ruling_type(ruling_number: str) -> str:
    """Coarse type from ruling-number prefix (case-insensitive).

    Returns one of: HQ, NY, NY_G, DD, HRL, LEGACY, OTHER.
    """
    if not ruling_number:
        return "OTHER"
    rn = ruling_number.upper()
    if rn.startswith("HRL"):
        return "HRL"
    if rn.startswith("DD"):
        return "DD"
    if rn[0] == "H":
        return "HQ"
    if rn[0] == "N":
        # NY-G transition (e.g. NY G87863) starts NY-G or sometimes 'G' prefix
        return "NY_G" if len(rn) > 1 and rn[1] == "G" else "NY"
    if rn[0] == "G":
        return "NY_G"
    if rn[0].isdigit():
        return "LEGACY"
    return "OTHER"


# ---------------------------------------------------------------------------
# Loaders (with pickle cache)
# ---------------------------------------------------------------------------

_RULINGS_CACHE = CACHE_DIR / "rulings.pkl"
_GRAPH_CACHE = CACHE_DIR / "graph.pkl"


def _load_rulings_from_db() -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT ruling_number, collection, ruling_date, subject, categories,
               tariffs_json, http_status, source_stage, json_path,
               incomplete_citation_network
        FROM rulings
        """,
        con,
    )
    con.close()

    df["tariffs"] = df["tariffs_json"].map(parse_tariffs)
    df["chapter"] = df["tariffs"].map(primary_chapter)
    df["section"] = df["chapter"].map(chapter_to_section)
    df["heading"] = df["tariffs"].map(primary_heading)
    df["subheading6"] = df["tariffs"].map(primary_subheading6)
    df["year"] = df["ruling_date"].map(parse_year)
    df["ruling_type"] = df["ruling_number"].map(ruling_type)
    df["decade"] = df["year"].map(lambda y: int(y // 10) * 10 if pd.notna(y) else pd.NA)
    df["fetched_ok"] = df["http_status"] == 200
    return df


def load_rulings(*, refresh: bool = False) -> pd.DataFrame:
    if not refresh and _RULINGS_CACHE.exists():
        return pickle.loads(_RULINGS_CACHE.read_bytes())
    df = _load_rulings_from_db()
    _RULINGS_CACHE.write_bytes(pickle.dumps(df))
    return df


def _load_graph_from_db(rulings: pd.DataFrame) -> nx.MultiDiGraph:
    """Multi-edge DiGraph: one edge per (citing, cited, edge_label) triple.

    Node attributes: chapter, section, heading, year, decade, ruling_type,
    subject, fetched_ok.
    Edge attribute: edge_label ('references', 'revokes', 'modifies', etc.).
    """
    con = sqlite3.connect(DB_PATH)
    edges = pd.read_sql_query(
        "SELECT citing, cited, edge_label, resolved FROM ruling_citations", con
    )
    con.close()

    G = nx.MultiDiGraph()

    # Add all rulings as nodes (even ones that are only-cited or only-citing,
    # so the graph isn't inconsistent with the metadata frame).
    attr_cols = ["chapter", "section", "heading", "subheading6", "year",
                 "decade", "ruling_type", "subject", "fetched_ok"]
    for _, row in rulings.iterrows():
        attrs = {c: row[c] for c in attr_cols}
        # Nones in pandas become NaN; for graph-attribute cleanliness coerce
        for k, v in list(attrs.items()):
            if pd.isna(v):
                attrs[k] = None
        G.add_node(row["ruling_number"], **attrs)

    for _, row in edges.iterrows():
        citing = row["citing"]
        cited = row["cited"]
        # Make sure both endpoints exist as nodes (some cited rulings might
        # have never been fetched / merged in).
        for n in (citing, cited):
            if n not in G:
                G.add_node(n, chapter=None, section=None, heading=None,
                           subheading6=None, year=None, decade=None,
                           ruling_type=ruling_type(n), subject=None,
                           fetched_ok=False)
        G.add_edge(citing, cited, edge_label=row["edge_label"],
                   resolved=bool(row["resolved"]))
    return G


def load_graph(*, refresh: bool = False) -> nx.MultiDiGraph:
    if not refresh and _GRAPH_CACHE.exists():
        return pickle.loads(_GRAPH_CACHE.read_bytes())
    df = load_rulings(refresh=refresh)
    G = _load_graph_from_db(df)
    _GRAPH_CACHE.write_bytes(pickle.dumps(G))
    return G


def references_only(G: nx.MultiDiGraph) -> nx.DiGraph:
    """Collapse the multigraph to a simple DiGraph keeping only `references` edges.

    Many analyses (degree distribution, communities, motifs) want a single,
    semantically-pure citation graph. Revocation/modification edges are studied
    separately in temporal/revocation.py.
    """
    R = nx.DiGraph()
    R.add_nodes_from(G.nodes(data=True))
    for u, v, data in G.edges(data=True):
        if data.get("edge_label") == "references":
            R.add_edge(u, v)
    return R


def edges_by_label(G: nx.MultiDiGraph, label: str) -> list[tuple[str, str]]:
    return [(u, v) for u, v, d in G.edges(data=True) if d.get("edge_label") == label]


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    refresh = "--refresh" in sys.argv
    df = load_rulings(refresh=refresh)
    G = load_graph(refresh=refresh)
    R = references_only(G)
    print(f"rulings:        {len(df):,}")
    print(f"  fetched_ok:   {df['fetched_ok'].sum():,}")
    print(f"  with year:    {df['year'].notna().sum():,}")
    print(f"  with chapter: {df['chapter'].notna().sum():,}")
    print(f"  with tariffs: {(df['tariffs'].map(len) > 0).sum():,}")
    print(f"graph (multi):  {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    print(f"graph (refs):   {R.number_of_nodes():,} nodes, {R.number_of_edges():,} edges")
    print(f"ruling_type distribution:")
    print(df["ruling_type"].value_counts().to_string())
    print(f"\nedge_label distribution:")
    from collections import Counter
    print(Counter(d["edge_label"] for _, _, d in G.edges(data=True)))
