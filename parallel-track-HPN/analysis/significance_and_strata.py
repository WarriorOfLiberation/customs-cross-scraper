"""Significance + stratification for HPN retrievers.

Loads per-query JSONLs from outputs/results/, computes:

  1. Wilcoxon paired tests of per-query reciprocal rank (H8) for each retriever
     vs the BM25-notes baseline. Tests whether the lift is non-trivially
     non-zero on a paired basis.

  2. Era-stratified leaderboard: H8 R@10 per retriever, bucketed by query year
     (decade). Tests whether the HPN lift is uniform across eras.

  3. Chapter-stratified leaderboard: H8 R@10 per retriever, bucketed by gold-
     leaf HTSUS chapter (top 10 chapters by query count). Tests whether the
     lift is uniform across product domains.

Outputs:
  parallel-track-HPN/outputs/tables/wilcoxon_vs_bm25_notes.csv
  parallel-track-HPN/outputs/tables/era_stratified_R@10.csv
  parallel-track-HPN/outputs/tables/chapter_stratified_R@10.csv
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from data import load_hpn_data  # noqa: E402

RESULTS_DIR = _HERE.parent / "outputs" / "results"
TABLES_DIR = _HERE.parent / "outputs" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

RETRIEVERS = ("bm25_leaf", "bm25_notes", "dense_leaf", "dense_notes",
              "hpn_ppr", "hpn_ppr_leaky")


def load_per_query() -> dict[str, dict[str, dict]]:
    """Return {retriever: {qid: row_dict}} for full-set runs."""
    out: dict[str, dict[str, dict]] = {}
    for ret in RETRIEVERS:
        path = RESULTS_DIR / f"{ret}.jsonl"
        if not path.exists():
            continue
        rows = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows[r["qid"]] = r
        out[ret] = rows
    return out


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank is not None else 0.0


def hit_at_k(rank: int | None, k: int) -> int:
    return 1 if rank is not None and rank <= k else 0


def write_wilcoxon(per_query: dict[str, dict[str, dict]]) -> Path:
    """Wilcoxon over per-query H8 reciprocal-rank, vs bm25_notes baseline."""
    if "bm25_notes" not in per_query:
        return TABLES_DIR / "wilcoxon_vs_bm25_notes.csv"
    base = per_query["bm25_notes"]
    common = set(base)
    for ret, rows in per_query.items():
        common &= set(rows)
    common_qids = sorted(common)

    rows_out = []
    base_rrs = np.array([reciprocal_rank(base[q]["h8_rank"]) for q in common_qids])
    base_hits = np.array([hit_at_k(base[q]["h8_rank"], 10) for q in common_qids])
    base_mrr = float(base_rrs.mean())
    base_r10 = float(base_hits.mean())

    rows_out.append({
        "retriever": "bm25_notes (reference)",
        "n": len(common_qids),
        "MRR_H8": f"{base_mrr:.4f}",
        "R@10_H8": f"{base_r10:.4f}",
        "delta_MRR_vs_bm25notes": "0.0000",
        "delta_R@10_vs_bm25notes": "0.0000",
        "wilcoxon_p_MRR_H8": "—",
        "wilcoxon_p_R@10_H8": "—",
    })
    for ret in RETRIEVERS:
        if ret == "bm25_notes" or ret not in per_query:
            continue
        rrs = np.array([reciprocal_rank(per_query[ret][q]["h8_rank"]) for q in common_qids])
        hits = np.array([hit_at_k(per_query[ret][q]["h8_rank"], 10) for q in common_qids])
        if np.any(rrs - base_rrs):
            try:
                p_rr = wilcoxon(rrs, base_rrs, zero_method="wilcox", alternative="two-sided").pvalue
            except ValueError:
                p_rr = float("nan")
        else:
            p_rr = 1.0
        if np.any(hits - base_hits):
            try:
                p_h = wilcoxon(hits, base_hits, zero_method="wilcox", alternative="two-sided").pvalue
            except ValueError:
                p_h = float("nan")
        else:
            p_h = 1.0
        rows_out.append({
            "retriever": ret,
            "n": len(common_qids),
            "MRR_H8": f"{rrs.mean():.4f}",
            "R@10_H8": f"{hits.mean():.4f}",
            "delta_MRR_vs_bm25notes": f"{rrs.mean() - base_mrr:+.4f}",
            "delta_R@10_vs_bm25notes": f"{hits.mean() - base_r10:+.4f}",
            "wilcoxon_p_MRR_H8": f"{p_rr:.2e}" if np.isfinite(p_rr) else "nan",
            "wilcoxon_p_R@10_H8": f"{p_h:.2e}" if np.isfinite(p_h) else "nan",
        })
    out = TABLES_DIR / "wilcoxon_vs_bm25_notes.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f"wrote {out}")
    print(f"  baseline (bm25_notes): MRR={base_mrr:.4f}  R@10={base_r10:.4f}  n={len(common_qids)}")
    for r in rows_out[1:]:
        print(f"  {r['retriever']:<15} ΔMRR={r['delta_MRR_vs_bm25notes']}  "
              f"ΔR@10={r['delta_R@10_vs_bm25notes']}  "
              f"p(R@10)={r['wilcoxon_p_R@10_H8']}")
    return out


def write_era_strata(per_query: dict[str, dict[str, dict]],
                      strata_map: dict[str, str]) -> Path:
    levels = ("R@10", "R@1", "MRR")
    by = defaultdict(lambda: defaultdict(list))  # by[stratum][retriever] = [hits/RRs]
    counts = defaultdict(int)
    for ret, rows in per_query.items():
        for qid, row in rows.items():
            s = strata_map.get(qid)
            if s is None:
                continue
            by[s][ret].append(row)
            if ret == next(iter(per_query)):
                counts[s] += 1

    rows_out = []
    for s in sorted(by):
        for ret in RETRIEVERS:
            rs = by[s].get(ret, [])
            if not rs:
                continue
            r10 = sum(hit_at_k(r["h8_rank"], 10) for r in rs) / len(rs)
            r1 = sum(hit_at_k(r["h8_rank"], 1) for r in rs) / len(rs)
            mrr = sum(reciprocal_rank(r["h8_rank"]) for r in rs) / len(rs)
            rows_out.append({"stratum": s, "n": len(rs), "retriever": ret,
                              "R@1_H8": f"{r1:.4f}", "R@10_H8": f"{r10:.4f}",
                              "MRR_H8": f"{mrr:.4f}"})

    out = TABLES_DIR / "era_stratified_R@10.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f"\nwrote {out}")
    return out


def write_chapter_strata(per_query: dict[str, dict[str, dict]],
                          chapter_map: dict[str, str], top_n: int = 10) -> Path:
    counts = defaultdict(int)
    sample_ret = next(iter(per_query))
    for qid in per_query[sample_ret]:
        c = chapter_map.get(qid)
        if c:
            counts[c] += 1
    top = [c for c, _ in sorted(counts.items(), key=lambda x: -x[1])[:top_n]]

    rows_out = []
    for c in top:
        for ret in RETRIEVERS:
            if ret not in per_query:
                continue
            rs = [r for qid, r in per_query[ret].items() if chapter_map.get(qid) == c]
            if not rs:
                continue
            r10 = sum(hit_at_k(r["h8_rank"], 10) for r in rs) / len(rs)
            r1 = sum(hit_at_k(r["h8_rank"], 1) for r in rs) / len(rs)
            mrr = sum(reciprocal_rank(r["h8_rank"]) for r in rs) / len(rs)
            rows_out.append({"chapter": c, "n": len(rs), "retriever": ret,
                              "R@1_H8": f"{r1:.4f}", "R@10_H8": f"{r10:.4f}",
                              "MRR_H8": f"{mrr:.4f}"})

    out = TABLES_DIR / "chapter_stratified_R@10.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f"wrote {out}")
    return out


def main():
    data = load_hpn_data()
    per_query = load_per_query()
    if not per_query:
        print("No per-query JSONLs found.")
        return

    write_wilcoxon(per_query)

    # Era stratification
    def decade(y) -> str | None:
        if y is None:
            return None
        try:
            yi = int(y)
        except (TypeError, ValueError):
            return None
        if yi < 1990: return "1980-1989"
        if yi < 2000: return "1990-1999"
        if yi < 2010: return "2000-2009"
        if yi < 2020: return "2010-2019"
        return "2020+"

    era_map = {q: decade(data.split.metadata.get(q, {}).get("year"))
               for q in data.queries}
    write_era_strata(per_query, era_map)

    # Chapter stratification (gold-leaf chapter)
    chapter_map = {q: data.gold_leaf[q][:2] for q in data.queries}
    write_chapter_strata(per_query, chapter_map)


if __name__ == "__main__":
    main()
