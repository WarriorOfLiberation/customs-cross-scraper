"""Co-citation rerank: BM25 → top-N seeds → Jaccard co-citation rerank.

Pipeline:
  1. Run BM25 → top-N candidates (N=100).
  2. For each candidate C in BM25 top-N:
       cocite_score(C) = | citers(C) ∩ BM25_topN | / | citers(C) ∪ BM25_topN |
     (Jaccard between C's in-neighborhood and the BM25-induced seed set.)
  3. Final score = α * normalized_BM25 + (1-α) * normalized_cocite.

Intuition: a candidate that is text-similar AND already cited by other
text-similar candidates is a stronger precedent than an isolated text-similar
candidate. This is a graph-aware rerank that doesn't require eigenvector-style
PPR computation — much cheaper, often surprisingly effective.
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
    def __init__(self, *, name: str = "bm25+cocite", N: int = 100,
                 alpha_bm25: float = 0.5,
                 bm25: Optional[BM25Retriever] = None):
        self.name = name
        self.N = N
        self.alpha_bm25 = alpha_bm25
        self._bm25 = bm25 or BM25Retriever()
        self._ids: list[str] = []
        self._id_to_idx: dict[str, int] = {}
        self._in_nbrs: dict[str, set[str]] = {}

    def index(self, split: Split) -> None:
        if self._bm25._bm25 is None:
            self._bm25.index(split)
        self._ids = list(split.corpus_ids)
        self._id_to_idx = {rn: i for i, rn in enumerate(self._ids)}
        self._in_nbrs = build_in_neighbors(set(self._ids))

    def retrieve(self, query_id: str, k: int,
                 query_text: Optional[str] = None) -> list[tuple[str, float]]:
        if query_text is None:
            raise ValueError("CocitationRerankRetriever needs query_text.")

        # 1. BM25 top-N
        bm25_scores = self._bm25.score_all(query_text)
        if query_id in self._id_to_idx:
            bm25_scores[self._id_to_idx[query_id]] = -np.inf

        topN = np.argpartition(-bm25_scores, kth=min(self.N, len(bm25_scores) - 1))[:self.N]
        topN = topN[np.argsort(-bm25_scores[topN])]
        topN = topN[bm25_scores[topN] > -np.inf]

        if len(topN) == 0:
            return []

        seed_set = set(self._ids[i] for i in topN)
        seed_set.discard(query_id)

        # 2. For each candidate (BM25 top-N), Jaccard with seed_set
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
        bm25_z = _zscore(bm25_scores[topN])
        cocite_z = _zscore(cocite_scores)
        combined = self.alpha_bm25 * bm25_z + (1 - self.alpha_bm25) * cocite_z

        # 4. Rank
        order = np.argsort(-combined)[:k]
        return [(self._ids[topN[i]], float(combined[i])) for i in order]
