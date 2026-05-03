"""Run all retrievers on the query set, save per-retriever JSONL results.

Usage:
    uv run python parallel-track/run.py                 # full run
    uv run python parallel-track/run.py --limit 50      # smoke
    uv run python parallel-track/run.py --retrievers bm25,bm25+ppr
    uv run python parallel-track/run.py --top-k 100     # how many candidates per query

Outputs (under parallel-track/outputs/results/):
    <retriever_name>.jsonl   one record per query: {qid, ranked: [(rn, score), ...]}
    <retriever_name>.summary.json  aggregate + stratified metrics
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import click

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

from data import load_split   # noqa: E402
from doctrinal import compute_tags   # noqa: E402
from eval import QueryResult, stratified_report   # noqa: E402

from retrievers.bm25 import BM25Retriever   # noqa: E402
from retrievers.random_baseline import RandomRetriever   # noqa: E402
from retrievers.cocite_rerank import CocitationRerankRetriever   # noqa: E402
from retrievers.ppr_rerank import PPRRerankRetriever   # noqa: E402
from retrievers.dense import DenseRetriever   # noqa: E402
from retrievers.hybrid import LinearHybridRetriever   # noqa: E402

OUTPUTS = _HERE / "outputs"
RESULTS = OUTPUTS / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def all_retrievers(*, share_bm25: BM25Retriever | None = None) -> dict:
    """Build the default retriever lineup. share_bm25 lets reranking variants
    skip rebuilding the BM25 index.

    `*+ppr` masks Q's outgoing edges (no leak). `*+ppr_leaky` leaves them in —
    kept as an ablation column so we can quantify the leak's contribution to
    any headline number.

    The full lineup (10 retrievers) covers:
      - random (sanity floor)
      - bm25 family (5): bm25, bm25+cocite, bm25+ppr, bm25+ppr_leaky
      - dense family (4): dense, bm25+dense, dense+cocite, dense+ppr, dense+ppr_leaky
    """
    bm25 = share_bm25 or BM25Retriever()
    dense = DenseRetriever()  # default model: BAAI/bge-large-en-v1.5

    return {
        "random": RandomRetriever(seed=42),
        # text-only family
        "bm25": bm25,
        "bm25+cocite": CocitationRerankRetriever(base=bm25),
        "bm25+ppr": PPRRerankRetriever(base=bm25, mask_query_out=True),
        "bm25+ppr_leaky": PPRRerankRetriever(base=bm25, mask_query_out=False),
        # dense family
        "dense": dense,
        "bm25+dense": LinearHybridRetriever(
            name="bm25+dense", components=[(bm25, 0.5), (dense, 0.5)]),
        "dense+cocite": CocitationRerankRetriever(base=dense),
        "dense+ppr": PPRRerankRetriever(base=dense, mask_query_out=True),
        "dense+ppr_leaky": PPRRerankRetriever(base=dense, mask_query_out=False),
    }


@click.command()
@click.option("--limit", type=int, default=None, help="Run on first N queries (smoke).")
@click.option("--retrievers", default=None,
              help="Comma-separated retrievers to run (default: all).")
@click.option("--top-k", default=100, show_default=True,
              help="Top-K candidates retrieved per query.")
@click.option("--seed-stratified", default=42, show_default=True,
              help="Seed for any random shuffling (results stable).")
@click.option("--gold-scope", type=click.Choice(["strict", "extended"]),
              default="strict", show_default=True,
              help="Gold scope: 'strict' = `references` edges only (default); "
                    "'extended' = all 5 typed CBP edge labels (refs + revokes/modifies + inverses).")
def main(limit, retrievers, top_k, seed_stratified, gold_scope):
    print(f"Loading split (gold_scope={gold_scope})...", flush=True)
    split = load_split(gold_scope=gold_scope)
    tags = compute_tags()
    doctrinal_qids = set(tags.keys())

    queries = split.queries[:limit] if limit else split.queries
    print(f"Corpus:   {len(split.corpus_ids):,} rulings")
    print(f"Queries:  {len(queries):,}  (doctrinal: "
          f"{sum(1 for q in queries if q in doctrinal_qids):,})")
    print(f"Top-K:    {top_k}")
    print()

    # Build BM25 once and share with reranking retrievers
    print("Indexing BM25 (shared)...", flush=True)
    t0 = time.time()
    shared_bm25 = BM25Retriever()
    shared_bm25.index(split)
    print(f"  done in {time.time() - t0:.1f}s")

    lineup = all_retrievers(share_bm25=shared_bm25)
    if retrievers:
        keep = set(retrievers.split(","))
        lineup = {n: r for n, r in lineup.items() if n in keep}
        if not lineup:
            print(f"No retrievers selected from: {','.join(keep)}")
            sys.exit(1)

    for name, r in lineup.items():
        if r is shared_bm25:
            continue  # already indexed
        print(f"Indexing {name}...", flush=True)
        t0 = time.time()
        r.index(split)
        print(f"  done in {time.time() - t0:.1f}s")

    # Warmup pass: retrievers with batched per-query work (DenseRetriever and
    # any hybrid that contains it) pre-encode all queries here so the per-query
    # loop becomes pure cache-lookup + matmul. BM25, random, and graph reranks
    # are no-ops by default. Run once across the whole lineup; components
    # shared between retrievers (the same DenseRetriever instance is used by
    # `dense`, `bm25+dense`, `dense+cocite`, `dense+ppr`, `dense+ppr_leaky`)
    # only encode once because the cache is keyed by query-text hash.
    query_texts = [split.query_text[q] for q in queries]
    seen_warmed: set[int] = set()
    for name, r in lineup.items():
        # Avoid double-warming the same Retriever instance shared across entries
        if id(r) in seen_warmed:
            continue
        seen_warmed.add(id(r))
        t0 = time.time()
        r.warmup(query_texts)
        elapsed = time.time() - t0
        if elapsed > 0.1:
            print(f"  [warmup] {name}: {elapsed:.1f}s")

    summary_table = []

    # Output filenames are suffixed with the gold scope so strict and extended
    # runs don't overwrite each other (and compare.py picks up both).
    scope_suffix = "" if gold_scope == "strict" else f".{gold_scope}"

    for name, r in lineup.items():
        print(f"\n=== Running retriever: {name} ===", flush=True)
        out_path = RESULTS / f"{name}{scope_suffix}.jsonl"
        summary_path = RESULTS / f"{name}{scope_suffix}.summary.json"

        results: list[QueryResult] = []
        t0 = time.time()
        with open(out_path, "w") as fout:
            for i, qid in enumerate(queries, start=1):
                qtext = split.query_text[qid]
                ranked = r.retrieve(qid, k=top_k, query_text=qtext)
                ranked_ids = [rn for rn, _ in ranked]
                fout.write(json.dumps({"qid": qid, "ranked": ranked}) + "\n")
                results.append(QueryResult(qid=qid, ranked=ranked_ids,
                                            gold=split.gold[qid]))
                if i % max(1, len(queries) // 10) == 0:
                    elapsed = time.time() - t0
                    eta = elapsed / i * (len(queries) - i)
                    print(f"  {i:>5}/{len(queries):>5}  "
                          f"({i/len(queries):>5.1%})  "
                          f"elapsed={elapsed:.1f}s  eta={eta:.1f}s",
                          flush=True)
        elapsed = time.time() - t0

        report = stratified_report(results, doctrinal_qids)
        report["retriever"] = name
        report["gold_scope"] = gold_scope
        report["queries"] = len(results)
        report["top_k"] = top_k
        report["elapsed_seconds"] = elapsed
        report["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        summary_path.write_text(json.dumps(report, indent=2))

        print(f"  Wrote {out_path.name} and {summary_path.name}  ({elapsed:.1f}s)")
        print(f"  {name} | overall: " +
              "  ".join(f"R@{k}={report['overall'][f'recall@{k}']:.3f}" for k in (5, 10, 20)))
        if report["doctrinal"].get("n_queries", 0) > 0:
            print(f"  {name} | doctrinal ({int(report['doctrinal']['n_queries'])}): " +
                  "  ".join(f"R@{k}={report['doctrinal'][f'recall@{k}']:.3f}" for k in (5, 10, 20)))
        if report["vanilla"].get("n_queries", 0) > 0:
            print(f"  {name} | vanilla    ({int(report['vanilla']['n_queries'])}): " +
                  "  ".join(f"R@{k}={report['vanilla'][f'recall@{k}']:.3f}" for k in (5, 10, 20)))

        summary_table.append(report)

    # Cross-retriever quick-look table at end
    print("\n\n=== Leaderboard (R@10 / R@20 / MRR / nDCG@10) ===")
    cols = ["retriever", "subset", "n", "R@10", "R@20", "MRR", "nDCG@10"]
    print("  " + "  ".join(f"{c:<14}" for c in cols))
    for s in summary_table:
        for subset in ("overall", "doctrinal", "vanilla"):
            sd = s.get(subset, {})
            n = int(sd.get("n_queries", 0))
            if n == 0:
                continue
            row = [s["retriever"], subset, str(n),
                   f"{sd['recall@10']:.3f}",
                   f"{sd['recall@20']:.3f}",
                   f"{sd['mrr']:.3f}",
                   f"{sd['ndcg@10']:.3f}"]
            print("  " + "  ".join(f"{v:<14}" for v in row))


if __name__ == "__main__":
    main()
