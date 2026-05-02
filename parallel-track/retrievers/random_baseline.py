"""Random retriever — sanity-check baseline.

If a real retriever fails to beat random, the experiment is broken.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Optional

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))

from data import Split  # noqa: E402
from retrievers.base import Retriever  # noqa: E402


class RandomRetriever(Retriever):
    name = "random"

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._ids: list[str] = []

    def index(self, split: Split) -> None:
        self._ids = list(split.corpus_ids)

    def retrieve(self, query_id: str, k: int,
                 query_text: Optional[str] = None) -> list[tuple[str, float]]:
        candidates = [c for c in self._ids if c != query_id]
        sample = self._rng.sample(candidates, k=min(k, len(candidates)))
        # Score = reverse rank so higher = better
        return [(rn, float(len(sample) - i)) for i, rn in enumerate(sample)]
