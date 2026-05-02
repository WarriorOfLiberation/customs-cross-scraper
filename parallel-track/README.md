# parallel-track — precedent-retrieval experiments

Experimental harness testing whether **graph-augmented retrieval beats
text-only BM25** on the precedent-prediction task — and whether the gain is
**concentrated on the ~10% doctrinally-complex subset** of queries.

## Hypothesis

The graph analysis (see `analysis/REPORT.md`) showed that:
- 70% of citation edges stay within the same HTS chapter (graph encodes
  product-area proximity)
- 74 Leiden communities at modularity 0.95 partially recover HTS structure
  (AMI=0.42), but ~58% of community signal is *orthogonal* to HTS taxonomy
- ~10% of rulings show signal of cross-chapter doctrinal reasoning
  (cross-section bridges, doctrinal communities, country-of-origin/essential-character keywords)

This implies **graph structure carries retrieval signal that text alone
misses**, especially for doctrinal queries. We test it directly.

## Task

Given a query ruling Q (text only, citations stripped from query body),
retrieve the K corpus rulings that Q actually cites.

- **Corpus**: every CBP ruling we have full text for (~9,300)
- **Queries**: the subset with ≥3 outgoing `references` edges to other corpus
  rulings (~1,000)
- **Gold**: the typed CBP-CBP `references` edges from `data/index.sqlite`
  (built from CBP-supplied structured fields, NOT LLM-extracted)
- **Metrics**: Recall@{5,10,20,50}, MRR, nDCG@10
- **Stratification**: doctrinal vs. vanilla (`doctrinal.py`)

## Retrievers

| name | description |
|---|---|
| `random` | sanity floor |
| `bm25` | text baseline (rank_bm25, simple lowercase + stopwords) |
| `bm25+cocite` | BM25 top-100 → Jaccard co-citation rerank (graph-aware, cheap) |
| `bm25+ppr` | BM25 top-100 seeds → Personalized PageRank rerank (graph-aware) |

Hybrid retrievers combine z-scored BM25 + z-scored graph signal at α=0.5
by default — tunable via constructor args.

## Run

```sh
# Full benchmark (~10-15 min for all 4 retrievers, 1000 queries)
uv run python parallel-track/run.py

# Smoke test (50 queries — ~1 min)
uv run python parallel-track/run.py --limit 50

# Subset of retrievers
uv run python parallel-track/run.py --retrievers bm25,bm25+cocite

# Build leaderboard CSV + Recall@K plot
uv run python parallel-track/compare.py
```

## Outputs

- `outputs/results/<retriever>.jsonl` — per-query ranked candidate lists
- `outputs/results/<retriever>.summary.json` — aggregate metrics + stratified
- `outputs/tables/leaderboard.csv` — main comparison table
- `outputs/tables/doctrinal_vs_vanilla_gap.csv` — the headline NLP finding
- `outputs/figures/recall_at_k.png` — Recall@K curves (overall / doctrinal / vanilla)

## What success looks like for the EMNLP paper

The headline claim we're trying to validate:
> *On the doctrinal subset, graph-augmented retrieval improves Recall@10 by
> ≥ 5 absolute points over BM25, and the improvement is significantly larger
> than the gain on the vanilla subset.*

If `bm25+ppr` shows e.g. R@10 = 0.42 on doctrinal vs BM25's 0.35, and
R@10 = 0.55 vs 0.54 on vanilla, that's a clean publishable result:
**graph helps where text fails, exactly as predicted by the doctrinal-community
finding from the analysis phase.**

## Extending

To add a retriever:
1. Subclass `retrievers/base.Retriever`
2. Implement `index(split)` and `retrieve(qid, k, query_text)`
3. Register in `run.py:all_retrievers()`

Natural next steps (not yet implemented):
- Dense retrieval (sentence-transformers + FAISS) — currently the missing
  text baseline that's stronger than BM25
- LLM-based reranker over BM25 top-20 (uses your existing OpenRouter setup)
- Heterogeneous graph PPR (add HTSUS subheading + GRI nodes to the graph)
- Chapter prior: rerank candidates whose chapter matches the query's chapter
  (cheap baseline of "graph signal" using just the homophily finding)
