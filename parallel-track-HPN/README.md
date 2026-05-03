# parallel-track-HPN

HTSUS-leaf retrieval over a heterogeneous precedent network (CBP rulings +
HTSUS taxonomy nodes). Headline contribution for the EMNLP 2026 submission.

See [REPORT.md](REPORT.md) for full methods, results, and reproducibility.

## Quick run

```sh
# bootstrap (one-time, ~3 min)
uv run python parallel-track-HPN/fetch_chapters.py
uv run python parallel-track-HPN/data.py --refresh

# all retrievers (~3 min, including one-time dense encoding pass)
uv run python parallel-track-HPN/run.py --retrievers all

# leaderboard + plot
uv run python parallel-track-HPN/compare.py

# §3 motivation analyses + §6 significance/stratification
uv run python parallel-track-HPN/analysis/htsus_leaf_concentration.py
uv run python parallel-track-HPN/analysis/leaf_description_lexical_overlap.py
uv run python parallel-track-HPN/analysis/precedent_fingerprint_purity.py
uv run python parallel-track-HPN/analysis/leaf_centrality_by_level.py
uv run python parallel-track-HPN/analysis/significance_and_strata.py
```

## Headline result

| Retriever | R@10 / H8 | MRR | p vs BM25-notes |
|---|---:|---:|---:|
| BM25 over leaf+notes | 0.248 | 0.130 | — |
| **HPN-PPR (proposed)** | **0.666** | **0.408** | 1.85 × 10⁻⁶⁷ |

+41.8 pp absolute (+168% relative). See [REPORT.md §1](REPORT.md#1-headline-result-full-split-954-queries--2493-leaves).

## Layout

```
parallel-track-HPN/
├── README.md                 # this file
├── REPORT.md                 # paper §5 source
├── data.py                   # builds extended graph + leaf corpus + gold mapping
├── fetch_chapters.py         # one-time fetch of missing USITC HTSUS chapters
├── run.py                    # orchestrator
├── compare.py                # leaderboard CSV + Recall@K plot
├── eval.py                   # per-query + aggregate metrics
├── leaf_retrievers/
│   ├── base.py
│   ├── bm25_leaf.py          # BM25 over leaf description (or +notes)
│   ├── dense_leaf.py         # BGE-M3 over leaf description (or +notes)
│   └── hpn_ppr.py            # the proposed retriever — masked PPR over the
│                             # heterogeneous graph, leaf-restricted output
├── analysis/                 # §3 motivation + §6 reviewer-defense scripts
│   ├── htsus_leaf_concentration.py
│   ├── leaf_description_lexical_overlap.py
│   ├── precedent_fingerprint_purity.py
│   ├── leaf_centrality_by_level.py
│   └── significance_and_strata.py
├── outputs/{results, tables, figures}/
└── .cache/{hts_chapters/, *.npy, *.pkl}
```

## Conceptual contract

`parallel-track/` retrieves *prior CBP rulings* given a query ruling. That's
an intermediate signal — useful but not customer-facing. HPN retrieves
*HTSUS subheadings* directly: the answer a customs broker actually wants.

The reformulation: HTSUS classification = retrieval over the typed precedent
graph extended with HTSUS-leaf nodes. Same masked-PPR machinery as
parallel-track, evaluated on a different node set.

`parallel-track/` is unmodified. HPN imports `Split` and the BGE-M3 cache
from it, but their experimental code stays separate.
