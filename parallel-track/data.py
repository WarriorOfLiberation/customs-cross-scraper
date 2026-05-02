"""Build the query / corpus split for the precedent-retrieval experiment.

Conceptually:
  corpus = every ruling we have full text for (~10K)
  queries = subset of corpus rulings that have >= MIN_GOLD_CITATIONS to OTHER
            corpus rulings (so recall metrics are well-defined)
  gold[q] = set of cited rulings (typed `references` edges from the SQLite graph)

We deliberately use the typed CBP-CBP graph from `build_graph` (not the LLM-
extracted Stage B citations) because it's based on CBP-supplied structured
fields, not LLM output — gold should be ground truth, not Gemma-extracted.

Usage:
    from parallel_track.data import load_split, strip_citations

    split = load_split()
    split.queries          # list[str] of query ruling_numbers
    split.gold             # dict[str, set[str]]
    split.corpus_text      # dict[str, str]   (subject + body, stripped of cite patterns)
    split.query_text       # dict[str, str]   (subject + body of query, citation-stripped)
"""
from __future__ import annotations

import json
import pickle
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Make sibling parallel-track/ files and repo-root analysis/ importable
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "index.sqlite"
RULINGS_DIR = ROOT / "data" / "rulings"
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
CACHE_DIR.mkdir(exist_ok=True)

# Tunables
MIN_GOLD_CITATIONS = 3      # queries must have >= this many gold citations
MIN_TEXT_CHARS = 800        # rulings with shorter text are excluded from corpus
MAX_TEXT_CHARS = 30_000     # body truncation (full chapter excerpts blow this rarely)


# Patterns that clearly identify a CBP ruling citation in body text.
# We strip these from the QUERY's text only (so BM25 can't trivially match
# 'HQ 955341' in the query body to the corpus document for HQ 955341).
# The corpus is left intact.
CITATION_PATTERNS = [
    re.compile(r"\bHQ\s*[A-Z]?\d{6,7}\b", re.I),
    re.compile(r"\bNY\s*[A-Z]?\d{5,7}\b", re.I),
    re.compile(r"\bHRL\s*\d{6,7}\b", re.I),
    re.compile(r"\bDD\s*\d{5,7}\b", re.I),
    re.compile(r"\bH\d{6}\b"),       # bare H-prefix ruling IDs in modern rulings
    re.compile(r"\bN\d{6}\b"),       # bare N-prefix ruling IDs
    re.compile(r"\bNYRL\s*[A-Z]?\d{5,7}\b", re.I),
]


def strip_citations(text: str) -> str:
    """Remove CBP-ruling-citation patterns from text. Used on QUERY only."""
    for pat in CITATION_PATTERNS:
        text = pat.sub(" [RULING_REF] ", text)
    return text


@dataclass
class Split:
    queries: list[str]                       # query ruling_numbers
    gold: dict[str, set[str]]                # query → set of cited rulings
    corpus_ids: list[str]                    # ordered corpus ruling_numbers
    corpus_text: dict[str, str]              # ruling_number → indexable text
    query_text: dict[str, str]               # ruling_number → text WITH citations stripped
    metadata: dict[str, dict]                # ruling_number → minimal metadata (year/chapter/section/subject)


def _load_text(rn: str) -> str | None:
    p = RULINGS_DIR / f"{rn}.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    subject = (d.get("subject") or "").strip()
    body = ""
    for k in ("text", "body", "raw_text"):
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            body = v.strip()
            break
    if not body:
        return None
    combined = f"{subject}\n\n{body}" if subject else body
    if len(combined) < MIN_TEXT_CHARS:
        return None
    return combined[:MAX_TEXT_CHARS]


def _build_split(min_gold: int = MIN_GOLD_CITATIONS) -> Split:
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    # Corpus = rulings with HTTP 200 AND text on disk
    rows = cur.execute(
        "SELECT ruling_number, ruling_date, subject, tariffs_json "
        "FROM rulings WHERE http_status=200"
    ).fetchall()
    corpus_text = {}
    metadata = {}
    for rn, rdate, subj, tjson in rows:
        text = _load_text(rn)
        if text is None:
            continue
        corpus_text[rn] = text

        # Minimal metadata
        year = None
        if rdate and rdate[:4].isdigit():
            try:
                year = int(rdate[:4])
            except ValueError:
                year = None

        chapter = None
        section = None
        try:
            tariffs = json.loads(tjson) if tjson else []
            for t in tariffs:
                digits = "".join(c for c in str(t) if c.isdigit())
                if len(digits) >= 2:
                    chapter = int(digits[:2])
                    break
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        metadata[rn] = {"year": year, "chapter": chapter, "subject": subj or ""}

    corpus_ids = sorted(corpus_text)

    # Gold = rulings.references → other corpus rulings
    gold: dict[str, set[str]] = {}
    edge_rows = cur.execute(
        "SELECT citing, cited FROM ruling_citations WHERE edge_label='references'"
    ).fetchall()
    corpus_set = set(corpus_text)
    for citing, cited in edge_rows:
        if citing in corpus_set and cited in corpus_set and citing != cited:
            gold.setdefault(citing, set()).add(cited)

    queries = sorted(rn for rn, g in gold.items() if len(g) >= min_gold)

    # Pre-strip queries' text
    query_text = {q: strip_citations(corpus_text[q]) for q in queries}

    con.close()
    return Split(
        queries=queries,
        gold={q: gold[q] for q in queries},
        corpus_ids=corpus_ids,
        corpus_text=corpus_text,
        query_text=query_text,
        metadata=metadata,
    )


def load_split(*, refresh: bool = False) -> Split:
    cache_path = CACHE_DIR / f"split_min{MIN_GOLD_CITATIONS}.pkl"
    if not refresh and cache_path.exists():
        try:
            return pickle.loads(cache_path.read_bytes())
        except (AttributeError, ModuleNotFoundError):
            # Cache pickled under a different __main__/import path. Rebuild.
            cache_path.unlink(missing_ok=True)
    split = _build_split()
    # Only write cache when we're imported (not run as __main__) so the pickle
    # stores `data.Split` rather than `__main__.Split` — otherwise other entry
    # points can't unpickle it.
    if __name__ != "__main__":
        cache_path.write_bytes(pickle.dumps(split))
    return split


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    refresh = "--refresh" in sys.argv
    split = load_split(refresh=refresh)
    print(f"Corpus: {len(split.corpus_ids):,} rulings")
    print(f"Queries: {len(split.queries):,} (min {MIN_GOLD_CITATIONS} gold each)")
    gold_sizes = [len(g) for g in split.gold.values()]
    import statistics
    print(f"Gold-set size — median: {int(statistics.median(gold_sizes))}, "
          f"max: {max(gold_sizes)}")

    # Check leakage: a citation pattern should NOT appear in stripped query text
    if split.queries:
        q = split.queries[0]
        raw = split.corpus_text[q]
        stripped = split.query_text[q]
        n_raw = sum(len(p.findall(raw)) for p in CITATION_PATTERNS)
        n_stripped = sum(len(p.findall(stripped)) for p in CITATION_PATTERNS)
        print(f"Leakage smoke (q={q}): raw cite-pattern matches={n_raw}, stripped={n_stripped}")
