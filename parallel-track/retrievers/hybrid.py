"""Linear-fusion hybrid retriever.

Z-scores each component's per-query score vector and returns a weighted sum.
Used to combine signals from heterogeneously-scaled retrievers (BM25 raw
scores vs. dense cosine in [-1, 1] vs. PPR stationary distribution).

Default usage:
    LinearHybridRetriever(name="bm25+dense",
                           components=[(bm25_instance, 0.5),
                                       (dense_instance, 0.5)])

The constructor accepts any Retriever exposing `score_all(query_text)`. Index
and warmup are forwarded to all components (idempotent — components check
their own internal state and skip if already indexed).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))

from data import Split  # noqa: E402
from retrievers.base import Retriever  # noqa: E402


def _zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    sd = a.std()
    if sd < 1e-12:
        return np.zeros_like(a)
    return (a - a.mean()) / sd


class LinearHybridRetriever(Retriever):
    def __init__(self, *, name: str,
                 components: list[tuple[Retriever, float]]):
        if not components:
            raise ValueError("LinearHybridRetriever needs at least one component.")
        self.name = name
        self._components = components
        self._ids: list[str] = []
        self._id_to_idx: dict[str, int] = {}

    def _component_indexed(self, r: Retriever) -> bool:
        return (getattr(r, "_bm25", None) is not None
                or getattr(r, "_embeddings", None) is not None)

    def index(self, split: Split) -> None:
        self._ids = list(split.corpus_ids)
        self._id_to_idx = {rn: i for i, rn in enumerate(self._ids)}
        for r, _ in self._components:
            if not self._component_indexed(r):
                r.index(split)

    def warmup(self, query_texts: list[str]) -> None:
        for r, _ in self._components:
            r.warmup(query_texts)

    def score_all(self, query_text: str) -> np.ndarray:
        out: Optional[np.ndarray] = None
        for r, w in self._components:
            z = _zscore(r.score_all(query_text))
            out = w * z if out is None else out + w * z
        return out  # type: ignore[return-value]

    def retrieve(self, query_id: str, k: int,
                 query_text: Optional[str] = None) -> list[tuple[str, float]]:
        if query_text is None:
            raise ValueError(f"{self.name} needs query_text.")
        scores = self.score_all(query_text).astype(np.float64, copy=True)
        if query_id in self._id_to_idx:
            scores[self._id_to_idx[query_id]] = -np.inf
        top = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top
                if scores[i] > -np.inf]
