"""HPN data layer: extended graph (rulings + HTSUS leaves), leaf corpus, gold mapping.

Conceptually:
  rulings (corpus) — ~9.3K from the parallel-track Split (filter: HTTP 200, has body text)
  htsus_leaf nodes — ~3K canonical 8-digit codes appearing in any in-corpus ruling's
                     tariffs[0]
  htsus_internal nodes — H4 + H6 ancestors derived from the H8 set

Edges:
  (ruling, references, ruling)         — pre-existing typed edges from build_graph
  (ruling, classifies_into, h8)        — from rulings.tariffs_json[0]
  (h8, child_of, h6); (h6, child_of, h4)  — taxonomy backbone

Leaf text comes from already-fetched USITC HTSUS chapter JSON files cached by
Stage B under data/bundles/*/references/hts_*.md. Each chapter file lists every
htsno-tagged entry under that heading. We dedupe by heading (the first cached
copy wins) and resolve a leaf description by walking the indent-tree until we
find an entry whose canonical 8-digit prefix matches.

Coverage caveat: bundles only cover chapters that some Stage-B sampled ruling
cited. For uncovered chapters we fall back to a heading-level placeholder
description ("HTS heading XXXX subheading YY item ZZ") and mark the leaf in
HPNData.leaf_missing_desc. The four motivation analyses report this coverage.
"""
from __future__ import annotations

import json
import pickle
import re
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _import_pt_data():
    """Load parallel-track/data.py under a unique name to avoid colliding with this
    HPN-local `data` module. Returns its `load_split` and `Split` symbols."""
    import importlib.util
    pt_data_path = _HERE.parent / "parallel-track" / "data.py"
    spec = importlib.util.spec_from_file_location("pt_data", pt_data_path)
    mod = importlib.util.module_from_spec(spec)
    # Register under both 'pt_data' and 'data' so the pickled Split (whose class
    # was defined under module name 'data' or 'pt_data' depending on import path)
    # round-trips correctly.
    sys.modules["pt_data"] = mod
    if "data" not in sys.modules or sys.modules["data"] is mod:
        # Only register under 'data' if there's no other 'data' module already
        # (this happens before our own __main__ has finished loading).
        sys.modules.setdefault("data", mod)
    spec.loader.exec_module(mod)
    return mod.load_split, mod.Split


load_split, Split = _import_pt_data()

ROOT = _HERE.parent
DB_PATH = ROOT / "data" / "index.sqlite"
BUNDLES_DIR = ROOT / "data" / "bundles"
CACHE_DIR = _HERE / ".cache"
CHAPTERS_CACHE = CACHE_DIR / "hts_chapters"
CACHE_DIR.mkdir(exist_ok=True)
CHAPTERS_CACHE.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# HTSUS code canonicalization
# ---------------------------------------------------------------------------

def canon_h8(raw: str) -> str | None:
    """Return the canonical 8-digit prefix of an HTSUS code string, or None.

    The CBP rulings store codes with assorted formats: '6702.90.3500',
    '8424.90.90', '8421.21.00', '8211.91.5060', etc. We strip non-digits
    and take the first 8 digits. Codes with fewer than 8 digits return None
    (heading- or chapter-level codes don't classify a ruling as a leaf).
    """
    digits = "".join(c for c in raw if c.isdigit())
    if len(digits) < 8:
        return None
    return digits[:8]


def h6(h8: str) -> str: return h8[:6]
def h4(h8: str) -> str: return h8[:4]
def chapter(h8: str) -> str: return h8[:2]


# ---------------------------------------------------------------------------
# Chapter JSON loader (from cached Stage B references)
# ---------------------------------------------------------------------------

_HTS_FILE_RE = re.compile(r"^hts_(\d{4})\.md$")
_JSON_BLOCK_RE = re.compile(r"```json\s*\n(.*?)\n```", re.S)


def _load_chapter_jsons() -> dict[str, list[dict]]:
    """Return {heading: parsed_entries} from both Stage-B bundles and our local
    chapter cache (parallel-track-HPN/.cache/hts_chapters/).

    Dedupes by heading number; cached JSON wins over bundle markdown so the
    fetcher can refresh stale entries.
    """
    by_heading: dict[str, list[dict]] = {}

    # Cached raw JSON (preferred)
    for path in CHAPTERS_CACHE.glob("*.json"):
        if not path.stem.isdigit() or len(path.stem) != 4:
            continue
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(entries, list):
            by_heading[path.stem] = entries

    # Bundle markdown (fill in anything not already cached)
    for path in BUNDLES_DIR.glob("*/references/hts_*.md"):
        m = _HTS_FILE_RE.match(path.name)
        if not m:
            continue
        heading = m.group(1)
        if heading in by_heading:
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        block = _JSON_BLOCK_RE.search(content)
        if not block:
            continue
        try:
            entries = json.loads(block.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(entries, list):
            by_heading[heading] = entries
    return by_heading


def _resolve_leaf(h8: str, entries: list[dict]) -> tuple[str, list[str], int] | None:
    """Resolve a leaf description in a chapter JSON.

    Walk entries in order, maintaining an indent stack of parent descriptions.
    Prefer the longest-prefix htsno match: an exact h8 match wins, then h7, h6,
    h5, h4. Many historical CBP-ruling tariff codes (e.g., '0201.30.60') don't
    survive subsequent HTSUS restructurings, so a graceful fallback to the
    nearest current ancestor is essential for ~30%+ of leaves.

    Returns (description, breadcrumb_path, prefix_match_length) or None.
    `prefix_match_length` is in [4, 8]; 8 = exact, 4 = heading-only.
    """
    path_stack: list[tuple[int, str]] = []
    best: tuple[str, list[str], int] | None = None  # (desc, path, prefix_len)
    best_len = 3  # only accept ≥4-digit (heading) matches

    for e in entries:
        try:
            ind = int(e.get("indent") or 0)
        except (TypeError, ValueError):
            ind = 0
        desc = (e.get("description") or "").strip()
        htsno = (e.get("htsno") or "").strip()
        while path_stack and path_stack[-1][0] >= ind:
            path_stack.pop()
        if desc:
            path_stack.append((ind, desc))
        if not htsno:
            continue
        digits = "".join(c for c in htsno if c.isdigit())
        if not digits:
            continue
        # Compute longest common prefix between this entry's digits and h8
        plen = 0
        for a, b in zip(digits, h8):
            if a == b:
                plen += 1
            else:
                break
        # Only consider entries whose digit-prefix is fully contained in h8 — i.e.,
        # this entry is an ancestor or the leaf itself, not a sibling at h8 length.
        if plen < min(len(digits), 8):
            continue
        if plen > best_len:
            breadcrumbs = [d for _, d in path_stack]
            best = (desc or (breadcrumbs[-1] if breadcrumbs else ""),
                    breadcrumbs, plen)
            best_len = plen
            if plen == 8:
                break  # exact match, can't do better
    return best


def _build_leaf_corpus(needed: set[str]) -> tuple[
    dict[str, str], dict[str, list[str]], dict[str, int]
]:
    """For each needed h8, resolve description + breadcrumb path.

    Returns:
        leaf_text:        {h8: short description}
        leaf_path:        {h8: breadcrumb list, top-down}
        match_prefix_len: {h8: 4..8}  prefix length the chapter JSON resolved at;
                          8 = exact leaf in current HTSUS, <8 = a current ancestor
                          (the historical leaf code has been restructured out)
    """
    chapters = _load_chapter_jsons()
    leaf_text: dict[str, str] = {}
    leaf_path: dict[str, list[str]] = {}
    match_len: dict[str, int] = {}
    for h8 in needed:
        heading = h8[:4]
        entries = chapters.get(heading)
        resolved = _resolve_leaf(h8, entries) if entries else None
        if resolved is not None:
            desc, breadcrumbs, plen = resolved
            leaf_text[h8] = desc
            leaf_path[h8] = breadcrumbs
            match_len[h8] = plen
        else:
            heading_desc = ""
            if entries:
                for e in entries[:2]:
                    if int(e.get("indent") or 0) == 0:
                        heading_desc = (e.get("description") or "").strip()
                        break
            if heading_desc:
                leaf_text[h8] = f"{heading_desc} (subheading {h8[4:6]} item {h8[6:8]})"
                leaf_path[h8] = [heading_desc]
                match_len[h8] = 4
            else:
                leaf_text[h8] = (f"HTS chapter {h8[:2]} heading {h8[:4]} "
                                  f"subheading {h8[4:6]} item {h8[6:8]}")
                leaf_path[h8] = [f"Chapter {h8[:2]}"]
                match_len[h8] = 0
    return leaf_text, leaf_path, match_len


# ---------------------------------------------------------------------------
# Internal-node text (H4 / H6 descriptions, useful for retrieval/expansion)
# ---------------------------------------------------------------------------

def _internal_descriptions(
    leaf_path: dict[str, list[str]], leaf_ids: list[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Aggregate H4 and H6 textual descriptions from leaf breadcrumbs.

    A breadcrumb path looks like
        [chapter_or_heading_desc, subheading_desc, ..., leaf_desc]
    The deepest non-leaf level usually corresponds to the H6 subheading; the
    top corresponds to the heading (H4). We take the first breadcrumb element
    as H4 description and the second-to-last as H6 description (fallback to H4
    if the path is too short).
    """
    h4_desc: dict[str, set[str]] = defaultdict(set)
    h6_desc: dict[str, set[str]] = defaultdict(set)
    for h8 in leaf_ids:
        path = leaf_path.get(h8) or []
        if path:
            h4_desc[h4(h8)].add(path[0])
            if len(path) >= 2:
                h6_desc[h6(h8)].add(path[-2] if len(path) >= 2 else path[-1])
            else:
                h6_desc[h6(h8)].add(path[-1])
    return ({k: " ; ".join(sorted(v)) for k, v in h4_desc.items()},
            {k: " ; ".join(sorted(v)) for k, v in h6_desc.items()})


# ---------------------------------------------------------------------------
# HPNData container
# ---------------------------------------------------------------------------

@dataclass
class HPNData:
    split: Split  # the underlying parallel-track Split (rulings, ref-graph, query text)
    # Query / gold mappings
    queries: list[str]
    gold_leaf: dict[str, str]   # query_ruling -> canonical 8-digit code
    gold_h10: dict[str, str]    # query_ruling -> 10-digit if available, else h8
    # Full classified-into map across the corpus (not just queries)
    classifies_into: dict[str, str]  # ruling -> leaf
    # Leaf universe
    leaf_ids: list[str]              # sorted distinct h8 codes appearing in classifies_into
    leaf_text: dict[str, str]        # leaf -> short description
    leaf_notes_text: dict[str, str]  # leaf -> breadcrumb-augmented description
    leaf_path: dict[str, list[str]]  # leaf -> [chapter, h4, h6, leaf] breadcrumb
    leaf_match_prefix_len: dict[str, int]  # {h8: 0..8}; 8 = exact in current HTSUS,
                                            # <8 = nearest-ancestor fallback (historical code)
    # Internal taxonomy
    h6_to_leaves: dict[str, list[str]]
    h4_to_leaves: dict[str, list[str]]
    h4_text: dict[str, str]
    h6_text: dict[str, str]
    # Convenience lookups
    leaf_to_idx: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if not self.leaf_to_idx:
            self.leaf_to_idx = {h8: i for i, h8 in enumerate(self.leaf_ids)}


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def _build(refresh: bool = False) -> HPNData:
    split = load_split(refresh=refresh)

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    rows = cur.execute(
        "SELECT ruling_number, tariffs_json FROM rulings WHERE http_status=200"
    ).fetchall()
    con.close()

    corpus_set = set(split.corpus_ids)
    classifies_into: dict[str, str] = {}
    gold_h10: dict[str, str] = {}
    for rn, tj in rows:
        if rn not in corpus_set or not tj:
            continue
        try:
            tariffs = json.loads(tj)
        except (json.JSONDecodeError, TypeError):
            continue
        if not tariffs:
            continue
        raw = str(tariffs[0])
        h8 = canon_h8(raw)
        if h8 is None:
            continue
        classifies_into[rn] = h8
        digits = "".join(c for c in raw if c.isdigit())
        gold_h10[rn] = digits[:10] if len(digits) >= 10 else h8

    queries = sorted(q for q in split.queries if q in classifies_into)
    gold_leaf = {q: classifies_into[q] for q in queries}

    leaf_ids = sorted(set(classifies_into.values()))
    leaf_text, leaf_path, leaf_match_len = _build_leaf_corpus(set(leaf_ids))

    # leaf_notes_text: breadcrumb-augmented (chapter/heading/subheading context)
    leaf_notes_text: dict[str, str] = {}
    for h8 in leaf_ids:
        path = leaf_path.get(h8, [])
        desc = leaf_text.get(h8, h8)
        leaf_notes_text[h8] = (" || ".join(path + [desc])
                                if path and path[-1] != desc else " || ".join(path) or desc)

    h4_text, h6_text = _internal_descriptions(leaf_path, leaf_ids)

    h6_to_leaves: dict[str, list[str]] = defaultdict(list)
    h4_to_leaves: dict[str, list[str]] = defaultdict(list)
    for h8 in leaf_ids:
        h6_to_leaves[h6(h8)].append(h8)
        h4_to_leaves[h4(h8)].append(h8)

    return HPNData(
        split=split,
        queries=queries,
        gold_leaf=gold_leaf,
        gold_h10=gold_h10,
        classifies_into=classifies_into,
        leaf_ids=leaf_ids,
        leaf_text=leaf_text,
        leaf_notes_text=leaf_notes_text,
        leaf_path=leaf_path,
        leaf_match_prefix_len=leaf_match_len,
        h6_to_leaves=dict(h6_to_leaves),
        h4_to_leaves=dict(h4_to_leaves),
        h4_text=h4_text,
        h6_text=h6_text,
    )


def load_hpn_data(refresh: bool = False) -> HPNData:
    cache = CACHE_DIR / "hpn_data.pkl"
    if not refresh and cache.exists():
        try:
            return pickle.loads(cache.read_bytes())
        except (AttributeError, ModuleNotFoundError):
            cache.unlink(missing_ok=True)
    data = _build(refresh=refresh)
    if __name__ != "__main__":
        cache.write_bytes(pickle.dumps(data))
    return data


# ---------------------------------------------------------------------------
# Smoke / --inspect
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import statistics

    refresh = "--refresh" in sys.argv
    data = load_hpn_data(refresh=refresh)

    print("=" * 60)
    print("HPNData inspection")
    print("=" * 60)
    print(f"Underlying Split corpus: {len(data.split.corpus_ids):,} rulings")
    print(f"Underlying Split queries (>=3 ruling cites): {len(data.split.queries):,}")
    print()
    print(f"HPN classified rulings (have tariffs[0] h8): "
          f"{len(data.classifies_into):,}")
    print(f"HPN queries (intersection): {len(data.queries):,}")
    print()
    print(f"Distinct H8 leaves: {len(data.leaf_ids):,}")
    print(f"Distinct H6 subheadings: {len(data.h6_to_leaves):,}")
    print(f"Distinct H4 headings: {len(data.h4_to_leaves):,}")
    print()
    # Coverage of HTSUS chapter JSON resolution
    plen_hist = defaultdict(int)
    for h8 in data.leaf_ids:
        plen_hist[data.leaf_match_prefix_len.get(h8, 0)] += 1
    print("Chapter-JSON resolution coverage (prefix-match length):")
    for plen in sorted(plen_hist):
        label = {8: "exact h8", 6: "h6", 4: "h4 / heading", 0: "no chapter at all"}.get(
            plen, f"h{plen}")
        print(f"  plen={plen} ({label}): {plen_hist[plen]:,} leaves "
              f"({100 * plen_hist[plen] / max(1, len(data.leaf_ids)):.1f}%)")
    print()

    # Leaf concentration
    leaf_freq = defaultdict(int)
    for leaf in data.classifies_into.values():
        leaf_freq[leaf] += 1
    freqs = sorted(leaf_freq.values(), reverse=True)
    print("Leaf frequency (rulings per leaf):")
    print(f"  total classified rulings: {sum(freqs):,}")
    print(f"  median: {int(statistics.median(freqs))}")
    print(f"  max:    {max(freqs)}")
    print(f"  >=5 examples: {sum(1 for f in freqs if f >= 5):,} leaves")
    print(f"  ==1 example:  {sum(1 for f in freqs if f == 1):,} leaves")
    print(f"  top-100 cover {sum(freqs[:100])}/{sum(freqs)} = "
          f"{100 * sum(freqs[:100]) / max(1, sum(freqs)):.1f}% of rulings")
    print()

    # Sample leaves
    print("Sample leaves with text:")
    for h8 in data.leaf_ids[:5]:
        print(f"  {h8}  {data.leaf_text[h8][:80]!r}")
        print(f"         path: {data.leaf_path[h8]}")
    print()
    print("Sample queries with gold leaf:")
    for q in data.queries[:5]:
        print(f"  {q} -> {data.gold_leaf[q]} ({data.leaf_text[data.gold_leaf[q]][:60]})")
