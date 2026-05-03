"""Retriever interface.

All retrievers share:
    .name: str           identifier used in result files / leaderboard
    .index(split)        build any precomputed structures (BM25 index, sparse
                         adjacency, etc.) — called once per experiment
    .retrieve(qid, k)    return up to k (candidate_id, score) pairs ranked by
                         relevance, EXCLUDING the query itself

Retrievers are stateless after `.index()` and so can be batch-run on many queries.
"""
from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))

from data import Split  # noqa: E402


class Retriever(ABC):
    name: str = "base"

    @abstractmethod
    def index(self, split: Split) -> None: ...

    def warmup(self, query_texts: list[str]) -> None:
        """Pre-compute things that make per-query `retrieve` fast.

        Default: no-op. DenseRetriever overrides to batch-encode the entire
        query set in one forward pass; LinearHybridRetriever overrides to
        forward warmup() to its components. BM25 / random / cocite / PPR
        do nothing here — their per-query work is already cheap.
        """

    @abstractmethod
    def retrieve(self, query_id: str, k: int) -> list[tuple[str, float]]: ...
