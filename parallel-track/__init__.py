"""parallel-track: precedent-retrieval experiments.

Hypothesis tested: graph-augmented retrieval (PPR rerank, co-citation rerank)
beats text-only BM25 on the precedent-prediction task — and the gain is
disproportionately large on the ~10% doctrinally-complex subset where citation
structure carries signal that text similarity misses.

Task definition: given a query ruling's text (citations stripped from query),
retrieve the K corpus rulings the query actually cites. Recall@K, MRR, nDCG@10.
Stratified by doctrinal vs. vanilla query subset.

Layout:
    data.py             query/corpus split + gold citations
    doctrinal.py        D1/D2/D3 union → set of doctrinal-flag rulings
    retrievers/
        base.py         Retriever interface
        bm25.py         text baseline
        random_baseline.py
        ppr_rerank.py   BM25 → top-K seeds → PPR rerank
        cocite_rerank.py BM25 → top-K seeds → Jaccard co-citation rerank
    eval.py             Recall@K, MRR, nDCG@10
    run.py              entry point
    compare.py          leaderboard
"""
