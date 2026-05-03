"""HPN orchestrator: run a retriever over the HPN query split, write per-query
predictions and a summary.

Usage:
  uv run python parallel-track-HPN/run.py --retriever bm25_notes
  uv run python parallel-track-HPN/run.py --retriever dense_notes --limit 50
  uv run python parallel-track-HPN/run.py --retrievers all
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from data import load_hpn_data, HPNData  # noqa: E402
from leaf_retrievers.base import LeafRetriever  # noqa: E402
from leaf_retrievers.bm25_leaf import BM25LeafRetriever  # noqa: E402
from leaf_retrievers.dense_leaf import DenseLeafRetriever  # noqa: E402
from leaf_retrievers.hpn_ppr import HPNPPRRetriever  # noqa: E402
from eval import evaluate_one, aggregate, write_jsonl, write_summary  # noqa: E402


OUTDIR = _HERE / "outputs" / "results"
OUTDIR.mkdir(parents=True, exist_ok=True)


def make_retriever(name: str) -> LeafRetriever:
    if name == "bm25_leaf":
        return BM25LeafRetriever(field="leaf")
    if name == "bm25_notes":
        return BM25LeafRetriever(field="notes")
    if name == "dense_leaf":
        return DenseLeafRetriever(field="leaf")
    if name == "dense_notes":
        return DenseLeafRetriever(field="notes")
    if name == "hpn_ppr":
        return HPNPPRRetriever(mask_query_out=True)
    if name == "hpn_ppr_leaky":
        return HPNPPRRetriever(mask_query_out=False)
    raise ValueError(f"unknown retriever: {name}")


ALL_BASELINES = ("bm25_leaf", "bm25_notes", "dense_leaf", "dense_notes")
ALL_HPN = ("hpn_ppr", "hpn_ppr_leaky")


def run_one(retriever: LeafRetriever, data: HPNData, queries: list[str],
            k_max: int = 100) -> list:
    query_texts = [data.split.query_text[q] for q in queries]
    retriever.warmup(query_texts)

    results = []
    t0 = time.time()
    for q, qtext in zip(queries, query_texts):
        ranked = retriever.retrieve(q, qtext, k=k_max)
        results.append(evaluate_one(q, data.gold_leaf[q], ranked))
    dt = time.time() - t0
    print(f"  [run] {len(queries)} queries in {dt:.1f}s "
          f"({1000*dt/max(1,len(queries)):.0f} ms/query)")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default=None,
                    help="single retriever name (e.g. bm25_notes)")
    ap.add_argument("--retrievers", default=None,
                    help="comma-separated list, or 'all'")
    ap.add_argument("--limit", type=int, default=None,
                    help="limit number of queries (smoke)")
    ap.add_argument("--k-max", type=int, default=100,
                    help="max top-K to retrieve and store")
    args = ap.parse_args()

    if args.retriever and args.retrievers:
        raise SystemExit("pass --retriever OR --retrievers, not both")
    if args.retrievers == "all":
        names = list(ALL_BASELINES) + list(ALL_HPN)
    elif args.retrievers == "baselines":
        names = list(ALL_BASELINES)
    elif args.retrievers == "hpn":
        names = list(ALL_HPN)
    elif args.retrievers:
        names = [n.strip() for n in args.retrievers.split(",") if n.strip()]
    elif args.retriever:
        names = [args.retriever]
    else:
        names = ["bm25_notes"]

    print("Loading HPN data...")
    data = load_hpn_data()
    print(f"  {len(data.queries):,} queries, {len(data.leaf_ids):,} leaves, "
          f"{len(data.classifies_into):,} classified rulings\n")

    queries = data.queries[:args.limit] if args.limit else data.queries

    for name in names:
        print(f"=== {name} ===")
        ret = make_retriever(name)
        ret.index(data)
        results = run_one(ret, data, queries, k_max=args.k_max)
        summary = aggregate(results)
        print(f"  R@1/H8={summary['H8']['R@1']:.3f}  "
              f"R@10/H8={summary['H8']['R@10']:.3f}  "
              f"R@10/H6={summary['H6']['R@10']:.3f}  "
              f"R@10/H4={summary['H4']['R@10']:.3f}  "
              f"MRR/H8={summary['H8']['MRR']:.3f}")

        suffix = f"_n{len(queries)}" if args.limit else ""
        jsonl_path = OUTDIR / f"{name}{suffix}.jsonl"
        summary_path = OUTDIR / f"{name}{suffix}.summary.json"
        write_jsonl(jsonl_path, results, name)
        write_summary(summary_path, summary, name)
        print(f"  wrote {jsonl_path.name}, {summary_path.name}\n")


if __name__ == "__main__":
    main()
