"""BM25 over HTSUS leaf descriptions only.

Each leaf's "document" is just its short description string (e.g.
"Pullovers, knitted: Of cotton: Other"). This is the deliberately weak lexical
baseline — leaf strings are 5-10 words; queries are ~1000 chars; vocabulary
mismatch is severe. Expected R@10 ≈ 0.10–0.20.

Variants:
  field='leaf'  — description only (this file's default)
  field='notes' — breadcrumb-augmented description (see bm25_notes.py)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import bm25s
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent.parent / "parallel-track" / "retrievers"))

from data import HPNData  # noqa: E402
from leaf_retrievers.base import LeafRetriever  # noqa: E402

# Reuse parallel-track's tokenizer to keep BM25 params consistent across the paper
from bm25 import tokenize  # noqa: E402  parallel-track/retrievers/bm25.py


class BM25LeafRetriever(LeafRetriever):
    """BM25 retriever over the leaf-text field of choice."""

    def __init__(self, *, field: str = "leaf", k1: float = 1.5,
                 b: float = 0.75, method: str = "lucene",
                 name: Optional[str] = None):
        if field not in ("leaf", "notes"):
            raise ValueError(f"field must be 'leaf' or 'notes', got {field!r}")
        self.field = field
        self.k1 = k1
        self.b = b
        self.method = method
        self.name = name or f"bm25_{field}"
        self._bm25: Optional[bm25s.BM25] = None
        self._leaf_ids: list[str] = []

    def index(self, data: HPNData) -> None:
        self._leaf_ids = list(data.leaf_ids)
        if self.field == "leaf":
            texts = [data.leaf_text.get(h8, h8) for h8 in self._leaf_ids]
        else:  # notes
            texts = [data.leaf_notes_text.get(h8, data.leaf_text.get(h8, h8))
                     for h8 in self._leaf_ids]
        tokenized = [tokenize(t) for t in texts]
        self._bm25 = bm25s.BM25(k1=self.k1, b=self.b, method=self.method)
        self._bm25.index(tokenized, show_progress=False)

    def score_leaves(self, query_text: str) -> np.ndarray:
        assert self._bm25 is not None
        scores = self._bm25.get_scores(tokenize(query_text))
        return scores.astype(np.float64, copy=False)
