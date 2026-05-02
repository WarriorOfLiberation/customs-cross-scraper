"""BM25 text retriever — the strong text-only baseline.

Tokenization is intentionally simple: lowercase, split on non-alphanumeric,
drop length-1 tokens, drop a small English-stopwords list. We don't apply
stemming or fancy NLP — BM25 with simple tokenization is the canonical
text-only IR baseline and what reviewers will benchmark against.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))

from rank_bm25 import BM25Okapi   # noqa: E402

from data import Split            # noqa: E402
from retrievers.base import Retriever  # noqa: E402


_STOPWORDS = frozenset("""
the of and to in a is for that as on by with or be this from at an it are was
were has have had not but if which when than then which has have they their
these those there can will would should may shall might could does do did so
also any all such no its s
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._bm25: Optional[BM25Okapi] = None
        self._ids: list[str] = []
        self._id_to_idx: dict[str, int] = {}

    def index(self, split: Split) -> None:
        self._ids = list(split.corpus_ids)
        self._id_to_idx = {rn: i for i, rn in enumerate(self._ids)}
        tokenized = [tokenize(split.corpus_text[rn]) for rn in self._ids]
        self._bm25 = BM25Okapi(tokenized, k1=self.k1, b=self.b)

    def score_all(self, query_text: str) -> np.ndarray:
        """Return BM25 score over the entire corpus, in self._ids order."""
        assert self._bm25 is not None
        return self._bm25.get_scores(tokenize(query_text))

    def retrieve(self, query_id: str, k: int,
                 query_text: Optional[str] = None) -> list[tuple[str, float]]:
        # query_text override is used by hybrid retrievers that want raw scores
        # without rebuilding tokenization.
        if query_text is None:
            raise ValueError("BM25Retriever needs query_text — use the helper "
                              "in run.py that passes split.query_text[qid].")
        scores = self.score_all(query_text)
        # Exclude the query itself
        if query_id in self._id_to_idx:
            scores[self._id_to_idx[query_id]] = -np.inf
        # Top-k without sorting full array
        top = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top
                if scores[i] > -np.inf]
