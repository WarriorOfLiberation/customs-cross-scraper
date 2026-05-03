"""HPN-PPR — Heterogeneous Precedent Network retrieval.

The headline retriever. Extends the typed citation graph with HTSUS-leaf and
HTSUS-internal nodes; runs masked Personalized PageRank over the union; reads
final scores at leaf nodes only.

Graph layout (single combined adjacency matrix):
    [0,        N_r)        ruling nodes        (parallel-track corpus order)
    [N_r,      N_r+N_l)    h8 leaf nodes       (data.leaf_ids order)
    [N_r+N_l,  N_r+N_l+N_6) h6 internal nodes
    [...,      N)            h4 internal nodes

Edges (all weighted uniformly within a row before row-normalization):
    (ruling i, references, ruling j)              — from build_graph
    (ruling i, classifies_into, leaf k)           — from rulings.tariffs[0]
    (leaf k, classified_by, ruling i)             — reverse (taxonomy smoothing)
    (leaf k, child_of, h6 m)                       — taxonomy up
    (h6 m, parent_of, leaf k)                      — taxonomy down (reverse)
    (h6 m, child_of, h4 p)                         — taxonomy up
    (h4 p, parent_of, h6 m)                        — taxonomy down (reverse)

Leak fix: in PPR power iteration, the query ruling's outgoing row is zeroed
each iteration. This prevents mass from flowing query → its own gold leaf via
the classifies_into edge. We extend the existing parallel-track leak fix to
account for the new edge type. The leak audit (mask on vs off) is published in
REPORT.md as a methodological hygiene point.

Procedure:
    1. Run BM25 over corpus rulings (reuse parallel-track BM25Retriever) →
       top-N base candidates.
    2. Build teleport vector: uniform mass on top-S of base ⊆ ruling indices.
    3. Run PPR over the heterogeneous graph for ~30 iterations, masking the
       query's outgoing row.
    4. Restrict final score vector to leaf indices.

Flags:
    mask_query_out=True       (default; produces hpn_ppr)
    mask_query_out=False      (the leaky variant; produces hpn_ppr_leaky)
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.sparse as sp

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent.parent / "parallel-track" / "retrievers"))

from data import HPNData  # noqa: E402
from leaf_retrievers.base import LeafRetriever  # noqa: E402
from bm25 import BM25Retriever  # noqa: E402  parallel-track/retrievers/bm25.py

ROOT = _HERE.parent.parent
DB_PATH = ROOT / "data" / "index.sqlite"


def _row_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    out_deg = np.asarray(A.sum(axis=1)).flatten()
    inv = np.zeros_like(out_deg)
    nz = out_deg > 0
    inv[nz] = 1.0 / out_deg[nz]
    return (sp.diags(inv) @ A).tocsr()


def _build_extended_adj(data: HPNData) -> tuple[
    sp.csr_matrix, dict[str, int], int, int, int, int
]:
    """Build the heterogeneous transition matrix.

    Returns (M, node_to_idx, n_ruling, n_leaf, n_h6, n_h4).
    M is row-stochastic (each non-dangling row sums to 1).
    """
    ruling_ids = list(data.split.corpus_ids)
    leaf_ids = list(data.leaf_ids)
    h6_ids = sorted(data.h6_to_leaves)
    h4_ids = sorted(data.h4_to_leaves)

    n_r, n_l, n_6, n_4 = len(ruling_ids), len(leaf_ids), len(h6_ids), len(h4_ids)
    N = n_r + n_l + n_6 + n_4

    ruling_to_idx = {rn: i for i, rn in enumerate(ruling_ids)}
    leaf_to_idx = {h8: n_r + i for i, h8 in enumerate(leaf_ids)}
    h6_to_idx = {h: n_r + n_l + i for i, h in enumerate(h6_ids)}
    h4_to_idx = {h: n_r + n_l + n_6 + i for i, h in enumerate(h4_ids)}

    rows: list[int] = []
    cols: list[int] = []

    # 1. ruling-references-ruling (directed)
    con = sqlite3.connect(DB_PATH)
    for citing, cited in con.execute(
        "SELECT citing, cited FROM ruling_citations WHERE edge_label='references'"
    ):
        if citing in ruling_to_idx and cited in ruling_to_idx:
            rows.append(ruling_to_idx[citing])
            cols.append(ruling_to_idx[cited])
    con.close()

    # 2. ruling-classifies_into-leaf (directed) + reverse classified_by
    for rn, h8 in data.classifies_into.items():
        if rn in ruling_to_idx and h8 in leaf_to_idx:
            ri, li = ruling_to_idx[rn], leaf_to_idx[h8]
            rows.append(ri); cols.append(li)
            rows.append(li); cols.append(ri)

    # 3. leaf-child_of-h6 + h6-parent_of-leaf (both directions for taxonomy smoothing)
    for h8, li in leaf_to_idx.items():
        h6_label = h8[:6]
        if h6_label in h6_to_idx:
            mi = h6_to_idx[h6_label]
            rows.append(li); cols.append(mi)
            rows.append(mi); cols.append(li)

    # 4. h6-child_of-h4 + h4-parent_of-h6
    for h6_label, mi in h6_to_idx.items():
        h4_label = h6_label[:4]
        if h4_label in h4_to_idx:
            pi = h4_to_idx[h4_label]
            rows.append(mi); cols.append(pi)
            rows.append(pi); cols.append(mi)

    A = sp.coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(N, N), dtype=np.float64
    ).tocsr()
    M = _row_normalize(A)

    # Combined node lookup: prefer rulings → leaves → h6 → h4
    node_to_idx: dict[str, int] = {}
    node_to_idx.update(ruling_to_idx)
    node_to_idx.update({f"leaf:{h8}": idx for h8, idx in leaf_to_idx.items()})
    node_to_idx.update({f"h6:{h}": idx for h, idx in h6_to_idx.items()})
    node_to_idx.update({f"h4:{h}": idx for h, idx in h4_to_idx.items()})

    return M, node_to_idx, n_r, n_l, n_6, n_4


def _personalized_pagerank(
    M: sp.csr_matrix,
    teleport: np.ndarray,
    alpha: float = 0.85,
    max_iter: int = 30,
    tol: float = 1e-6,
    mask_out_idx: Optional[int] = None,
) -> np.ndarray:
    """Standard masked PPR power iteration.

    Lifted from parallel-track/retrievers/ppr_rerank.py — same semantics.
    Setting mask_out_idx zeros the query node's mass before each propagation
    step, equivalent to deleting all its outgoing edges.
    """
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
        s = p_new.sum()
        if s > 0:
            p_new = p_new / s
        if np.linalg.norm(p_new - p, ord=1) < tol:
            return p_new
        p = p_new
    return p


class HPNPPRRetriever(LeafRetriever):
    """Heterogeneous-graph PPR with leaf-restricted output.

    Caches the extended transition matrix in-memory across queries (built once
    in `index()`). Each query: BM25 seeds (re-uses the parallel-track BM25
    impl), one PPR run, restrict to leaf indices, sort.
    """

    def __init__(
        self, *,
        N_seeds: int = 100,
        seed_top: int = 20,
        ppr_alpha: float = 0.85,
        ppr_iter: int = 30,
        mask_query_out: bool = True,
        bm25_base: Optional[BM25Retriever] = None,
        name: Optional[str] = None,
    ):
        self.N = N_seeds
        self.seed_top = seed_top
        self.ppr_alpha = ppr_alpha
        self.ppr_iter = ppr_iter
        self.mask_query_out = mask_query_out
        self._bm25 = bm25_base if bm25_base is not None else BM25Retriever()
        suffix = "" if mask_query_out else "_leaky"
        self.name = name or f"hpn_ppr{suffix}"
        self._M: Optional[sp.csr_matrix] = None
        self._n_r = 0
        self._n_l = 0
        self._ruling_ids: list[str] = []
        self._leaf_ids: list[str] = []
        self._ruling_to_idx: dict[str, int] = {}

    def index(self, data: HPNData) -> None:
        # BM25 over rulings — uses the parallel-track Split (which is data.split)
        self._bm25.index(data.split)
        self._ruling_ids = list(data.split.corpus_ids)
        self._leaf_ids = list(data.leaf_ids)
        self._ruling_to_idx = {rn: i for i, rn in enumerate(self._ruling_ids)}
        M, _, n_r, n_l, _, _ = _build_extended_adj(data)
        self._M = M
        self._n_r = n_r
        self._n_l = n_l

    def _retrieve_with_qid(
        self, query_id: Optional[str], query_text: str
    ) -> np.ndarray:
        """Run masked PPR for one query; return scores aligned with self._leaf_ids."""
        # 1. BM25 → top-N seed rulings
        base_scores = self._bm25.score_all(query_text).astype(np.float64, copy=True)
        if query_id and query_id in self._ruling_to_idx:
            base_scores[self._ruling_to_idx[query_id]] = -np.inf
        K = min(self.N, len(base_scores))
        topN = np.argpartition(-base_scores, kth=K - 1)[:K]
        topN = topN[np.argsort(-base_scores[topN])]
        topN = topN[base_scores[topN] > -np.inf]
        if len(topN) == 0:
            return np.zeros(self._n_l)

        # 2. Teleport: uniform on top-S seeds (positions inside the ruling block)
        seed_idx = topN[:self.seed_top]
        N = self._M.shape[0]
        teleport = np.zeros(N)
        teleport[seed_idx] = 1.0
        if query_id and query_id in self._ruling_to_idx:
            teleport[self._ruling_to_idx[query_id]] = 0.0

        # 3. PPR with optional query-row mask
        mask_idx = None
        if self.mask_query_out and query_id and query_id in self._ruling_to_idx:
            mask_idx = self._ruling_to_idx[query_id]
        ppr = _personalized_pagerank(
            self._M, teleport,
            alpha=self.ppr_alpha, max_iter=self.ppr_iter, mask_out_idx=mask_idx,
        )

        # 4. Restrict to leaf block
        return ppr[self._n_r:self._n_r + self._n_l]

    def score_leaves(self, query_text: str) -> np.ndarray:
        """Score-only path for callers that don't have a query_id (won't apply leak fix)."""
        return self._retrieve_with_qid(None, query_text)

    def retrieve(
        self, query_id: str, query_text: str, k: int
    ) -> list[tuple[str, float]]:
        scores = self._retrieve_with_qid(query_id, query_text)
        K = min(k, len(scores))
        top = np.argpartition(-scores, kth=K - 1)[:K]
        order = top[np.argsort(-scores[top])]
        return [(self._leaf_ids[i], float(scores[i])) for i in order]
