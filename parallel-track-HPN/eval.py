"""Per-level retrieval evaluation for HPN.

Predictions: ranked list of h8 leaf IDs.
Gold:        a single h8 (the query ruling's tariffs[0]).

Per-level metrics:
  H8 hit @ K = gold leaf is in top-K
  H6 hit @ K = any leaf in top-K shares the gold's first 6 digits
  H4 hit @ K = any leaf in top-K shares the gold's first 4 digits

For each level we compute:
  Recall@K  (here = hit-rate, since there's exactly 1 gold leaf at H8 level)
  MRR       (mean reciprocal rank of the first matching leaf for that level)

We also report results stratified by leaf-frequency bucket and by HTSUS chapter.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


KS = (1, 3, 5, 10, 20, 50, 100)


def _level_match(pred: str, gold: str, level: int) -> bool:
    """level ∈ {4, 6, 8}; pred and gold must share the first `level` digits."""
    return pred[:level] == gold[:level]


@dataclass
class QueryResult:
    qid: str
    gold: str
    pred: list[str]              # ranked top-K leaves
    pred_scores: list[float]
    h4_rank: Optional[int]        # 1-indexed; None = no match in top-K
    h6_rank: Optional[int]
    h8_rank: Optional[int]


def evaluate_one(
    qid: str, gold: str, ranked: list[tuple[str, float]]
) -> QueryResult:
    leaves = [l for l, _ in ranked]
    scores = [s for _, s in ranked]

    def first_match_rank(level: int) -> Optional[int]:
        for i, leaf in enumerate(leaves, 1):
            if _level_match(leaf, gold, level):
                return i
        return None

    return QueryResult(
        qid=qid,
        gold=gold,
        pred=leaves,
        pred_scores=scores,
        h4_rank=first_match_rank(4),
        h6_rank=first_match_rank(6),
        h8_rank=first_match_rank(8),
    )


def aggregate(results: list[QueryResult], ks=KS) -> dict:
    """Aggregate per-level Recall@K and MRR over a list of QueryResults."""
    n = len(results)
    summary: dict = {"n_queries": n}
    if n == 0:
        return summary
    for level, attr in [(4, "h4_rank"), (6, "h6_rank"), (8, "h8_rank")]:
        ranks = [getattr(r, attr) for r in results]
        per_k = {}
        for k in ks:
            hits = sum(1 for r in ranks if r is not None and r <= k)
            per_k[f"R@{k}"] = hits / n
        # MRR over found ranks (0 contribution for misses)
        rr = [1.0 / r if r is not None else 0.0 for r in ranks]
        per_k["MRR"] = float(np.mean(rr))
        summary[f"H{level}"] = per_k
    return summary


def write_jsonl(path: Path, results: list[QueryResult], retriever_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in results:
            f.write(json.dumps({
                "qid": r.qid,
                "gold": r.gold,
                "pred_top": r.pred[:50],         # truncate to keep file small
                "pred_scores": r.pred_scores[:50],
                "h4_rank": r.h4_rank,
                "h6_rank": r.h6_rank,
                "h8_rank": r.h8_rank,
                "retriever": retriever_name,
            }) + "\n")


def write_summary(path: Path, summary: dict, retriever_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"retriever": retriever_name, **summary}
    path.write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------
# Stratification
# ---------------------------------------------------------------------------

def stratify_by(
    results: list[QueryResult], strata_map: dict[str, str], ks=KS
) -> dict[str, dict]:
    """Compute per-stratum aggregates.

    strata_map: qid -> stratum label. Queries not in the map are skipped.
    """
    by_stratum: dict[str, list[QueryResult]] = {}
    for r in results:
        s = strata_map.get(r.qid)
        if s is None:
            continue
        by_stratum.setdefault(s, []).append(r)
    return {s: aggregate(rs, ks=ks) for s, rs in by_stratum.items()}
