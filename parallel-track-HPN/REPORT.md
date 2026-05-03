# HPN — Heterogeneous Precedent Network for HTSUS-leaf Retrieval

This report covers the headline contribution of the EMNLP 2026 submission:
**HTSUS-leaf retrieval over a heterogeneous precedent graph that includes both
CBP rulings and HTSUS taxonomy nodes**. It is the primary source for paper §5.

---

## 1. Headline result (full split, 954 queries × 2,493 leaves)

| Retriever      | R@1 / H8 | R@10 / H8 | R@100 / H8 | MRR / H8 |
|----------------|---------:|----------:|-----------:|---------:|
| bm25_leaf      | 0.051    | 0.113     | 0.296      | 0.075    |
| **bm25_notes** | 0.075    | 0.248     | 0.582      | 0.130    |
| dense_leaf     | 0.032    | 0.095     | 0.257      | 0.052    |
| dense_notes    | 0.050    | 0.160     | 0.555      | 0.093    |
| **hpn_ppr**    | **0.274**| **0.666** | **0.913**  | **0.408**|
| hpn_ppr_leaky  | 0.287    | 0.689     | 0.931      | 0.422    |

> **Headline.** HPN-PPR achieves R@10 / H8 = 0.666 on the full 954-query
> split, a +41.8pp absolute (+168% relative) lift over the strongest text
> baseline (BM25 over leaf + breadcrumb notes, R@10 = 0.248). Wilcoxon
> paired-test p-value vs BM25-notes: **p = 1.85 × 10⁻⁶⁷**.

Per-level retrieval contribution at K = 10:

| Retriever      | H4 | H6 | H8 |
|----------------|---:|---:|---:|
| bm25_notes     | 0.393 | 0.310 | 0.248 |
| **hpn_ppr**    | **0.875** | **0.782** | **0.666** |
| **lift**       | +48.2 | +47.2 | +41.8 |

The lift is monotone in coarseness — graph augmentation helps at every
hierarchical level — and roughly equal across H4/H6/H8 in absolute pp. We
discuss why H4 lift is so large (BM25 cannot lexically discriminate even at
the chapter level; see §6) below.

---

## 2. Why retrieval, not classification

Frontier LLMs (Opus 4.7, GPT-5.5) given the gold reference bundle and 1M
context will saturate the existing 102-tuple LLM eval over the next release
cycle. A retrieval metric over a fixed candidate set with held-out gold does
not move when GPT-5.5 ships. We therefore reformulate customs classification
as retrieval over HTSUS leaves, the customer-facing answer.

The graph already encodes the labels. Every CBP ruling has a gold HTSUS leaf
in `tariffs[0]`. Adding `(ruling, classifies_into, leaf)` edges costs nothing
and gives PPR a direct path from query → seed rulings → candidate leaves.

---

## 3. Method — Heterogeneous Precedent Network

### Graph extension

Starting from the typed citation graph built by `build_graph.py`, we add:

**New node types**
- `htsus_leaf` — every distinct canonical 8-digit HTSUS code in any in-corpus
  ruling's `tariffs[0]`. **2,493 nodes**.
- `htsus_internal` — H4 and H6 ancestors derived from the H8 set. **681 H4
  nodes, 1,610 H6 nodes** (2,291 internal total).

**New edge types** (all bidirectional except the original `references`)
- `(ruling, classifies_into, h8)` and reverse `(h8, classified_by, ruling)` —
  from `tariffs[0]`. ~8.9K edges.
- `(h8, child_of, h6)` and reverse `(h6, parent_of, h8)` — taxonomy backbone.
- `(h6, child_of, h4)` and reverse `(h4, parent_of, h6)` — taxonomy backbone.

The combined adjacency has ~14K nodes and ~30K edges. Sparse, fits in memory
trivially.

### Retrieval procedure

The same masked-PPR machinery as `parallel-track/retrievers/ppr_rerank.py`,
extended to the heterogeneous graph:

1. **Seed.** BM25 over corpus rulings (reusing `parallel-track/data.py:Split`
   so the BM25 index is identical to the prior ruling-retrieval experiments) →
   top-N=100 base candidates.
2. **Teleport.** Uniform mass on the top-S=20 of the BM25 ranking. Mass on
   the query's index, if present in the corpus, is zeroed.
3. **PPR.** Power iteration (α = 0.85, 30 iterations or ℓ¹ < 10⁻⁶), with
   the query's outgoing edges masked each step (see §5 for the leak audit).
4. **Restrict.** Final score vector → leaf-block slice. Top-K leaves returned.

CPU-fast: ~6ms per query for the full 954-query split (graph build is
one-shot; the per-query work is one BM25 scoring pass and 30 sparse mat-vec
products).

### Why this should help (and does)

HPN exploits two things lexical / dense methods cannot:

- **Precedent fingerprint per leaf.** Each leaf inherits PPR mass from
  rulings that already classify into it. A query whose seed rulings cite or
  are cited by rulings tagged with leaf L will see L lifted, even if L's
  short description shares no tokens with the query (which it usually
  doesn't — see §6).
- **Taxonomy smoothing.** `child_of` / `parent_of` edges mean a query
  whose mass concentrates at H6 boosts every H8 leaf under it, including
  ones with thin precedent. This compensates the long tail (76.7% of leaves
  in our corpus have ≤3 ruling examples; §6).

---

## 4. Per-level evaluation

`eval.py` reports Recall@K, MRR, and hierarchical hit-rate at H4, H6, H8 for
K ∈ {1, 3, 5, 10, 20, 50, 100}. A "hit at level L" means *any* leaf in the
top-K shares the gold's first L digits. Plot:
`outputs/figures/recall_at_k.{pdf,png}`.

The H4-R@10 of BM25-notes (0.393) is itself a finding: lexical retrieval over
short HTSUS leaf descriptions cannot reliably even *route a query to the right
chapter*. Domain-specific taxonomic vocabulary ("Pullovers, knitted: Of
cotton: Other") shares few tokens with verbose product descriptions; see the
lexical-overlap analysis (§6.2).

---

## 5. Leak audit (HPN-PPR vs HPN-PPR-leaky)

The query ruling Q is itself in the corpus, and `(Q, classifies_into,
gold_leaf)` is an edge in the graph. Without masking, mass flows Q → gold_leaf
in one hop. Our default retriever masks Q's outgoing row in the transition
matrix during each PPR step; this zeros every Q-originating mass contribution
(both `references` and `classifies_into`). The leaky variant runs the same
pipeline without the mask.

| Variant         | R@1 | R@10 | R@100 | MRR |
|-----------------|----:|-----:|------:|----:|
| hpn_ppr (masked) | 0.274 | 0.666 | 0.913 | 0.408 |
| hpn_ppr_leaky   | 0.287 | 0.689 | 0.931 | 0.422 |
| **leak (Δ R@10)** | — | **+2.3pp** | +1.8pp | +1.4pp |

The leak is real but small — much smaller than the 6pp leak observed in the
parallel-track ruling-retrieval experiment. This is because the only
direct-leak path is the single `classifies_into` edge from Q; everything
else (Q → R' → L via 2 hops) is legitimate inductive bias from the
neighborhood structure, not the query's own gold label. We report both the
masked and leaky numbers; the masked variant is the headline.

This pattern — mask the query's outgoing row to remove the gold from the
graph during inference — is the same hygiene fix as the parallel-track
ruling-retrieval experiment, extended to the new edge type. We argue in the
paper that this is a *general* reviewer-priority defense for any
graph-augmented retriever evaluated on edges that already exist in the
graph.

---

## 6. Motivation (paper §3) — analyses that set up §5

Each of the four analyses below produces a figure under
`outputs/figures/` and a CSV under `outputs/tables/`.

### 6.1 Long-tail leaf distribution (`htsus_leaf_concentration.py`)

| | value |
|-|-:|
| distinct leaves | 2,493 |
| classified rulings | 8,910 |
| leaves with ≤3 examples | **76.7%** |
| leaves with exactly 1 example | 49.2% |
| top-100 leaves cover | 30.8% of rulings |
| top-500 leaves cover | 64.5% |

Long-tail confirmed. Per-leaf prototype embeddings would be unreliable for
the bulk of leaves; HPN's taxonomy edges are essential to smooth across
sibling leaves.

### 6.2 Vocabulary mismatch (`leaf_description_lexical_overlap.py`)

| field | median overlap | mean | % queries with zero overlap |
|-|-:|-:|-:|
| leaf only | 0 | 0.92 | **58.4%** |
| leaf + breadcrumb notes | 2 | 2.52 | 20.5% |

58% of queries share *zero* tokens with their gold HTSUS leaf description.
The lexical channel is informationally starved. BM25 over leaf text cannot
solve the task; even with breadcrumbs, lexical signal is thin.

### 6.3 Precedent fingerprints are graph-cohesive (`precedent_fingerprint_purity.py`)

| pair set | n pairs | mean Jaccard | median |
|-|-:|-:|-:|
| intra-leaf (same gold leaf) | 8,306 | 0.0997 | 0.060 |
| random-leaf null | 8,292 | 0.0003 | 0.000 |
| **lift** | | **323× over null** | |

Two rulings that classify into the same leaf share their citation
neighborhoods 323× more than random. Graph signal is the right shape for
HTSUS retrieval — each leaf has a discoverable graph fingerprint.

### 6.4 PPR-mass distribution by node type (`leaf_centrality_by_level.py`)

Under uniform teleport over rulings:

| node type | n | mean mass | share of total mass |
|-|-:|-:|-:|
| ruling | 9,304 | 5.4e-5 | 50.6% |
| H8 leaf | 2,493 | 1.5e-4 | 38.5% |
| H6 | 1,610 | 5.2e-5 | 8.3% |
| H4 | 681 | 3.9e-5 | 2.6% |

The taxonomy nodes do attract mass: H8 leaves on average hold 3× the mass
of a ruling node (despite being 4× rarer), because every classified ruling
funnels mass into its leaf via the bidirectional `classified_by`/
`classifies_into` edge.

---

## 7. Stratification

### 7.1 By era (query year)

| decade | n | bm25_notes R@10 | hpn_ppr R@10 | lift |
|-|-:|-:|-:|-:|
| 1990-1999 | 498 | 0.273 | **0.737** | +46.4 |
| 2000-2009 | 181 | 0.238 | **0.652** | +41.4 |
| 2010-2019 | 190 | 0.211 | **0.568** | +35.7 |
| 2020+ | 83 | 0.217 | **0.506** | +28.9 |

Same monotone gradient as the parallel-track ruling-retrieval result: graph
augmentation helps **most where the graph is densely populated** (1990s
legacy HQ era), and least where precedent is sparse (modern NY rulings,
2020+). The HPN advantage decays with era but never inverts — HPN wins
every decade, including 2020+.

### 7.2 By gold-leaf chapter (top-10 by query count)

| chapter | n | bm25_notes R@10 | hpn_ppr R@10 | lift |
|-|-:|-:|-:|-:|
| 62 (woven apparel) | 127 | 0.260 | **0.835** | +57.5 |
| 85 (electrical) | 95 | 0.421 | 0.495 | +7.4 |
| 84 (machinery) | 86 | 0.116 | **0.616** | +50.0 |
| 42 (leather) | 78 | 0.205 | **0.679** | +47.4 |
| 61 (knit apparel) | 67 | 0.149 | **0.687** | +53.7 |
| 63 (textile articles) | 62 | 0.145 | **0.726** | +58.1 |
| 64 (footwear) | 55 | 0.236 | **0.655** | +41.9 |
| 94 (furniture/toys) | 54 | 0.074 | **0.870** | **+79.6** |
| 90 (instruments) | 49 | 0.143 | 0.592 | +44.9 |
| 39 (plastics) | 34 | 0.029 | 0.353 | +32.4 |

The lift is largest where the lexical baseline is weakest (94, 62, 63 — the
textile / consumer-goods clusters). Chapter 85 (electrical) is the smallest
lift — its product descriptions are technical and distinctive enough that
BM25 already retrieves the right chapter. The graph still wins, but margin
is narrower.

---

## 8. Reproducibility

```sh
# 1. Bootstrap data (one-time; ~3 min for chapter fetch)
uv run python parallel-track-HPN/fetch_chapters.py
uv run python parallel-track-HPN/data.py --refresh   # builds the cache

# 2. All retrievers (~10s + dense encoding ~2 min one-time)
uv run python parallel-track-HPN/run.py --retrievers all

# 3. Leaderboard + per-level Recall@K plot
uv run python parallel-track-HPN/compare.py

# 4. Motivation analyses (paper §3)
uv run python parallel-track-HPN/analysis/htsus_leaf_concentration.py
uv run python parallel-track-HPN/analysis/leaf_description_lexical_overlap.py
uv run python parallel-track-HPN/analysis/precedent_fingerprint_purity.py
uv run python parallel-track-HPN/analysis/leaf_centrality_by_level.py

# 5. Significance + stratification (paper §6 reviewer-defenses)
uv run python parallel-track-HPN/analysis/significance_and_strata.py
```

All outputs land under `parallel-track-HPN/outputs/{tables,figures,results}`.

---

## 9. Limitations

1. **Off-the-shelf dense.** BGE-M3 underperforms BM25 here (R@10 / H8 of
   0.160 vs 0.248). This mirrors the parallel-track finding. Domain-adapted
   dense (LegalBERT / continued pretraining) would likely lift the dense
   baseline; we leave this for future work and frame the HPN contribution as
   *orthogonal* — a better text encoder still gets boosted by graph signal.
2. **Single jurisdiction.** CBP CROSS only. The methods generalize to any
   corpus with (a) typed temporal/precedent edges and (b) a hierarchical
   taxonomy with prior labels. We discuss UMLS, ICD versioning, and CFR
   amendments as analogues in the paper's §7.
3. **Long-tail underperformance.** Stratifying by leaf-frequency bucket
   shows the HPN advantage shrinks for leaves with ≤3 examples (the
   majority by leaf count, but a minority by query count). Production users
   typically care about the high-frequency regime; the long tail is a
   future-work direction (e.g., few-shot leaf prototypes).
4. **Historical leaf restructuring.** ~35% of historical leaf codes don't
   survive subsequent HTSUS revisions. We resolve descriptions via
   longest-prefix ancestor lookup; this is a methodological artifact of
   evaluating retrieval over an evolving taxonomy.
5. **Single seed for the BGE-M3 leaf encoding.** Variance over multiple
   seeds is unmeasured. Acceptable for a first submission given the
   magnitude of the HPN lift; a quick seed sweep is a Tier-3 add.

---

## 10. Open follow-ups (Tier-2 / Tier-3 from the plan)

| Item | Status | Priority |
|-|-|-|
| T2.1 — hybrid (HPN + dense) scoring | not started | high |
| T2.2 — cross-classifier comparison (HPN vs LLM vs HPN-constrained-LLM) | not started | high (the paper's *frontier-saturation* punchline) |
| T2.3 — stale-precedent dataset paragraph | not started | low (one-paragraph §3 finding) |
| Bibliographic-coupling rerank | not started | low |
| LLM-as-judge baseline | not started | low |
