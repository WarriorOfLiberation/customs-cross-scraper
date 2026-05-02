"""IR metrics: Recall@K, MRR, nDCG@K. Stratified by doctrinal vs. vanilla.

Each retriever produces per-query ranked candidate lists. We evaluate against
gold (the rulings the query actually cites). Metrics are computed per-query
and averaged.

The stratified report breaks queries into:
    doctrinal — query is in the D1 ∪ D2 ∪ D3 union from doctrinal.py
    vanilla   — everything else

The headline finding the experiment is testing: graph-augmented retrievers
should beat BM25 by a larger margin on the doctrinal subset.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

import numpy as np


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    hits = sum(1 for r in ranked[:k] if r in gold)
    return hits / len(gold)


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    for i, r in enumerate(ranked, start=1):
        if r in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """Binary-relevance nDCG@K. Each gold hit contributes 1; gain discounted by log2(rank+1)."""
    if not gold:
        return 0.0
    dcg = 0.0
    for i, r in enumerate(ranked[:k], start=1):
        if r in gold:
            dcg += 1.0 / math.log2(i + 1)
    # Ideal DCG: assume up to min(k, |gold|) hits at top ranks
    ideal_hits = min(k, len(gold))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


@dataclass
class QueryResult:
    qid: str
    ranked: list[str]
    gold: set[str]


def per_query_metrics(qr: QueryResult, ks: tuple[int, ...] = (5, 10, 20, 50)) -> dict:
    out = {f"recall@{k}": recall_at_k(qr.ranked, qr.gold, k) for k in ks}
    out["mrr"] = reciprocal_rank(qr.ranked, qr.gold)
    out["ndcg@10"] = ndcg_at_k(qr.ranked, qr.gold, 10)
    out["n_gold"] = len(qr.gold)
    return out


def aggregate(results: list[QueryResult],
              ks: tuple[int, ...] = (5, 10, 20, 50)) -> dict:
    """Mean over queries of each metric. Returns a flat dict."""
    if not results:
        return {}
    rows = [per_query_metrics(r, ks) for r in results]
    keys = [k for k in rows[0].keys() if k != "n_gold"]
    agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    agg["n_queries"] = len(results)
    agg["mean_n_gold"] = float(np.mean([r["n_gold"] for r in rows]))
    return agg


def stratified_report(results: list[QueryResult],
                      doctrinal_qids: set[str],
                      ks: tuple[int, ...] = (5, 10, 20, 50)) -> dict:
    overall = aggregate(results, ks)
    doc = aggregate([r for r in results if r.qid in doctrinal_qids], ks)
    van = aggregate([r for r in results if r.qid not in doctrinal_qids], ks)
    return {"overall": overall, "doctrinal": doc, "vanilla": van}
