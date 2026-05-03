"""Co-citation rerank: <base> → top-N seeds → Jaccard co-citation rerank.

Pipeline:
  1. Run <base> retriever → top-N candidates (N=100). Base is any Retriever
     exposing `score_all(query_text) -> ndarray` — BM25 by default, but we
     also use this with DenseRetriever via `base=dense_instance`.
  2. For each candidate C in base top-N:
       cocite_score(C) = | citers(C) ∩ base_topN | / | citers(C) ∪ base_topN |
     (Jaccard between C's in-neighborhood and the base-induced seed set.)
  3. Final score = α * normalized_<base> + (1-α) * normalized_cocite.

Intuition: a candidate that is base-similar AND already cited by other
base-similar candidates is a stronger precedent than an isolated base-similar
candidate. This is a graph-aware rerank that doesn't require eigenvector-style
PPR computation — much cheaper, often surprisingly effective.

Q masking: the leak path "Q ∈ citers(C) for any C that Q cites" is closed at
retrieve-time by `citers - {query_id}`. The base retriever may have its own
leak surface (e.g., dense, BM25 with un-stripped queries) — that's the base's
responsibility to address.
"""
from __future__ import annotations

import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))

from data import Split  # noqa: E402
from retrievers.base import Retriever  # noqa: E402
from retrievers.bm25 import BM25Retriever  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = ROOT / "data" / "index.sqlite"


def build_in_neighbors(corpus_ids: set[str]) -> dict[str, set[str]]:
    """For each ruling, the set of corpus rulings that cite it (in-neighbors)."""
    in_nbrs: dict[str, set[str]] = defaultdict(set)
    con = sqlite3.connect(DB_PATH)
    for citing, cited in con.execute(
        "SELECT citing, cited FROM ruling_citations WHERE edge_label='references'"
    ):
        if citing in corpus_ids and cited in corpus_ids:
            in_nbrs[cited].add(citing)
    con.close()
    return dict(in_nbrs)


def _zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    sd = a.std()
    if sd < 1e-12:
        return np.zeros_like(a)
    return (a - a.mean()) / sd


class CocitationRerankRetriever(Retriever):
    def __init__(self, *, name: Optional[str] = None, N: int = 100,
                 alpha_base: float = 0.5,
                 base: Optional[Retriever] = None):
        self._base = base if base is not None else BM25Retriever()
        self.name = name or f"{self._base.name}+cocite"
        self.N = N
        self.alpha_base = alpha_base
        self._ids: list[str] = []
        self._id_to_idx: dict[str, int] = {}
        self._in_nbrs: dict[str, set[str]] = {}

    def _base_indexed(self) -> bool:
        # BM25 stores its index in `_bm25`; Dense stores it in `_embeddings`.
        # Either non-None signals that the base is ready.
        return (getattr(self._base, "_bm25", None) is not None
                or getattr(self._base, "_embeddings", None) is not None)

    def index(self, split: Split) -> None:
        if not self._base_indexed():
            self._base.index(split)
        self._ids = list(split.corpus_ids)
        self._id_to_idx = {rn: i for i, rn in enumerate(self._ids)}
        self._in_nbrs = build_in_neighbors(set(self._ids))

    def warmup(self, query_texts: list[str]) -> None:
        # Forward to the base — Dense uses this to batch-encode queries.
        self._base.warmup(query_texts)

    def retrieve(self, query_id: str, k: int,
                 query_text: Optional[str] = None) -> list[tuple[str, float]]:
        if query_text is None:
            raise ValueError(f"{self.name} needs query_text.")

        # 1. Base retriever scores → top-N
        base_scores = self._base.score_all(query_text).astype(np.float64, copy=True)
        if query_id in self._id_to_idx:
            base_scores[self._id_to_idx[query_id]] = -np.inf

        topN = np.argpartition(-base_scores, kth=min(self.N, len(base_scores) - 1))[:self.N]
        topN = topN[np.argsort(-base_scores[topN])]
        topN = topN[base_scores[topN] > -np.inf]

        if len(topN) == 0:
            return []

        seed_set = set(self._ids[i] for i in topN)
        seed_set.discard(query_id)

        # 2. For each candidate, Jaccard with seed_set (Q excluded from citers)
        cocite_scores = np.zeros(len(topN))
        for j, idx in enumerate(topN):
            rn = self._ids[idx]
            citers = self._in_nbrs.get(rn, set()) - {query_id}
            if not citers:
                continue
            inter = len(citers & seed_set)
            union = len(citers | seed_set)
            cocite_scores[j] = inter / union if union else 0.0

        # 3. Combine (using z-scored signals)
        base_z = _zscore(base_scores[topN])
        cocite_z = _zscore(cocite_scores)
        combined = self.alpha_base * base_z + (1 - self.alpha_base) * cocite_z

        # 4. Rank
        order = np.argsort(-combined)[:k]
        return [(self._ids[topN[i]], float(combined[i])) for i in order]
