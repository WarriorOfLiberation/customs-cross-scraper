"""LeafRetriever interface.

Symmetric to parallel-track/retrievers/base.py but the universe being scored is
HTSUS leaves (~2.5K), not corpus rulings.

  index(data)            build any precomputed structures (BM25 index, encoded
                         embeddings, sparse adjacency, etc.) — once per experiment
  warmup(queries)        optional batch precompute (dense uses this)
  score_leaves(qtext)    return scores indexed by data.leaf_ids order
  retrieve(qid, qtext, k) return up to k (leaf_id, score) pairs ranked by relevance
"""
from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from data import HPNData  # noqa: E402


class LeafRetriever(ABC):
    name: str = "leaf-base"

    @abstractmethod
    def index(self, data: HPNData) -> None: ...

    def warmup(self, query_texts: list[str]) -> None:
        """Pre-compute query-side state (e.g. dense encodes). Default no-op."""

    @abstractmethod
    def score_leaves(self, query_text: str) -> np.ndarray:
        """Return scores indexed by data.leaf_ids order, shape (n_leaves,)."""

    def retrieve(
        self, query_id: str, query_text: str, k: int
    ) -> list[tuple[str, float]]:
        scores = self.score_leaves(query_text).astype(np.float64, copy=False)
        if k >= len(scores):
            order = np.argsort(-scores)
        else:
            top = np.argpartition(-scores, kth=k)[:k]
            order = top[np.argsort(-scores[top])]
        return [(self._leaf_ids[i], float(scores[i])) for i in order]

    # subclasses must populate this in index()
    _leaf_ids: list[str] = []
