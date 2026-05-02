"""PPR-rerank retriever: BM25 → top-N seeds → Personalized PageRank → combine.

Pipeline:
  1. Run BM25 on query → top-N text-similar candidates (default N=100)
  2. Build a teleport vector: uniform mass on the top-S BM25 candidates (S=20)
  3. Run Personalized PageRank on the citation graph for ~30 iterations
  4. Final score = α * normalized_BM25 + (1-α) * normalized_PPR
  5. Return top-k by final score

The intuition: BM25 picks text-similar candidates; PPR favors candidates that
are *graph-tightly-clustered* with those text-similar candidates. A candidate
that is text-similar AND graph-central to the BM25-induced neighborhood gets
lifted; an isolated text-similar candidate gets pushed down.

This is a clean hybrid that doesn't require any training and gives the graph
a fair shot to add value beyond text alone.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.sparse as sp

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))

from data import Split  # noqa: E402
from retrievers.base import Retriever  # noqa: E402
from retrievers.bm25 import BM25Retriever  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = ROOT / "data" / "index.sqlite"


def build_sparse_adj(corpus_ids: list[str]) -> sp.csr_matrix:
    """Row-stochastic transition matrix from `references` edges restricted to corpus.

    M[i, j] = 1/out_deg(i)  if i cites j, both in corpus
    M[i, :] = 0  if i has no out-edges (dangling — handled by uniform teleport)
    """
    id_to_idx = {rn: i for i, rn in enumerate(corpus_ids)}
    N = len(corpus_ids)

    rows, cols = [], []
    con = sqlite3.connect(DB_PATH)
    cur = con.execute(
        "SELECT citing, cited FROM ruling_citations WHERE edge_label='references'"
    )
    for citing, cited in cur:
        if citing in id_to_idx and cited in id_to_idx:
            rows.append(id_to_idx[citing])
            cols.append(id_to_idx[cited])
    con.close()

    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N), dtype=np.float64)
    A = A.tocsr()

    # Row-normalize. Dangling rows (out_deg=0) handled below at PPR time.
    out_deg = np.asarray(A.sum(axis=1)).flatten()
    row_inv = np.zeros_like(out_deg)
    nz = out_deg > 0
    row_inv[nz] = 1.0 / out_deg[nz]
    D = sp.diags(row_inv)
    return (D @ A).tocsr()


def personalized_pagerank(M: sp.csr_matrix, teleport: np.ndarray,
                           alpha: float = 0.85, max_iter: int = 30,
                           tol: float = 1e-6,
                           mask_out_idx: Optional[int] = None) -> np.ndarray:
    """Standard PPR power iteration.

    p_{t+1} = α * M^T @ p_t + (1-α) * teleport

    If ``mask_out_idx`` is set, the query node's outgoing edges are removed for
    the duration of the run. Implemented by zeroing p[mask_out_idx] before each
    matrix multiplication — equivalent to deleting all of node mask_out_idx's
    outgoing edges (because M^T @ p contributes M[i,j]*p[i] at column j, and
    setting p[i]=0 zeros every row-i contribution).

    This is the leakage fix: when retrieving for query Q, Q's gold targets are
    Q's outgoing references — they must not be reachable via Q in the graph.
    """
    N = M.shape[0]
    teleport = teleport / teleport.sum() if teleport.sum() > 0 else teleport
    p = teleport.copy()
    Mt = M.T.tocsr()
    for _ in range(max_iter):
        if mask_out_idx is not None:
            p_for_prop = p.copy()
            p_for_prop[mask_out_idx] = 0.0
        else:
            p_for_prop = p
        p_new = alpha * (Mt @ p_for_prop) + (1 - alpha) * teleport
        # Mass conservation: re-normalize because M may have dangling rows
        s = p_new.sum()
        if s > 0:
            p_new = p_new / s
        if np.linalg.norm(p_new - p, ord=1) < tol:
            return p_new
        p = p_new
    return p


def _zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    sd = a.std()
    if sd < 1e-12:
        return np.zeros_like(a)
    return (a - a.mean()) / sd


class PPRRerankRetriever(Retriever):
    """BM25 + PPR rerank.

    By default, ``mask_query_out=True`` removes the query's outgoing edges
    from the graph during PPR computation. This prevents the obvious leak
    where mass flows through Q to its own gold targets.

    Set mask_query_out=False to run the leaky version (for the ablation
    that quantifies how much of the headline gain came from the leak).
    """

    def __init__(self, *, name: str = "bm25+ppr", N: int = 100, seed_top: int = 20,
                 alpha_bm25: float = 0.5, ppr_alpha: float = 0.85,
                 ppr_iter: int = 30, bm25: Optional[BM25Retriever] = None,
                 mask_query_out: bool = True):
        self.name = name
        self.N = N
        self.seed_top = seed_top
        self.alpha_bm25 = alpha_bm25
        self.ppr_alpha = ppr_alpha
        self.ppr_iter = ppr_iter
        self.mask_query_out = mask_query_out
        self._bm25 = bm25 or BM25Retriever()
        self._M: Optional[sp.csr_matrix] = None
        self._ids: list[str] = []
        self._id_to_idx: dict[str, int] = {}

    def index(self, split: Split) -> None:
        # Re-use BM25 index if already built; otherwise build
        if self._bm25._bm25 is None:
            self._bm25.index(split)
        self._ids = list(split.corpus_ids)
        self._id_to_idx = {rn: i for i, rn in enumerate(self._ids)}
        self._M = build_sparse_adj(self._ids)

    def retrieve(self, query_id: str, k: int,
                 query_text: Optional[str] = None) -> list[tuple[str, float]]:
        if query_text is None:
            raise ValueError("PPRRerankRetriever needs query_text.")
        # 1. BM25 top-N
        bm25_scores = self._bm25.score_all(query_text)
        if query_id in self._id_to_idx:
            bm25_scores[self._id_to_idx[query_id]] = -np.inf

        topN = np.argpartition(-bm25_scores, kth=min(self.N, len(bm25_scores) - 1))[:self.N]
        topN = topN[np.argsort(-bm25_scores[topN])]
        topN = topN[bm25_scores[topN] > -np.inf]

        if len(topN) == 0:
            return []

        # 2. Teleport vector: uniform on top-S of BM25
        seed_idx = topN[:self.seed_top]
        teleport = np.zeros(len(self._ids))
        teleport[seed_idx] = 1.0
        if query_id in self._id_to_idx:
            teleport[self._id_to_idx[query_id]] = 0.0

        # 3. PPR (with the query's outgoing edges masked out, by default)
        mask_idx = None
        if self.mask_query_out and query_id in self._id_to_idx:
            mask_idx = self._id_to_idx[query_id]
        ppr = personalized_pagerank(self._M, teleport,
                                     alpha=self.ppr_alpha,
                                     max_iter=self.ppr_iter,
                                     mask_out_idx=mask_idx)

        # 4. Combine on the union of (BM25 top-N) + (PPR top-N) — we want
        #    to give graph-only candidates a chance to surface even if BM25
        #    didn't see them.
        ppr_topN = np.argpartition(-ppr, kth=min(self.N, len(ppr) - 1))[:self.N]
        candidate_idx = np.unique(np.concatenate([topN, ppr_topN]))
        if query_id in self._id_to_idx:
            candidate_idx = candidate_idx[candidate_idx != self._id_to_idx[query_id]]

        bm25_z = _zscore(bm25_scores[candidate_idx])
        ppr_z = _zscore(np.log1p(ppr[candidate_idx]))
        combined = self.alpha_bm25 * bm25_z + (1 - self.alpha_bm25) * ppr_z

        # 5. Rank
        order = np.argsort(-combined)[:k]
        return [(self._ids[candidate_idx[i]], float(combined[i])) for i in order]
