# parallel-track — Precedent retrieval on the CROSS citation graph

A research-grade writeup of the precedent-retrieval experiments we built off the
graph analysis. Aimed at co-authors and the EMNLP-paper narrative. The numbered
sections track the actual chronology — context → hypothesis → method → result →
leak audit → reframing → scale-up reframing.

> **Update 1 (after at-scale benchmark and query alignment).** The first
> version of this report drew its headline from a 50-query smoke run, which
> suggested graph augmentation specifically rescues doctrinally-complex
> queries. The full 1,000-query benchmark (after fixing the BM25
> implementation, replacing full-body queries with product-description
> queries, and verifying gold scope) shows a different pattern: graph
> augmentation helps everyone, but it helps *vanilla* queries slightly more
> than *doctrinal* ones. The original smoke was biased toward legacy
> 1980s-90s HQ rulings (alphabetical-sort artifact) where the doctrinal
> pattern is strongest. The honest headline is now a methods claim about
> overall lift, not a doctrinal-rescue claim. See §11 for the full reframing.

> **Update 2 (after dense retrieval ablations).** Added five new retrievers
> built on `BAAI/bge-m3` (1024-dim, 8192-token context):
> `dense`, `bm25+dense`, `dense+cocite`, `dense+ppr` (masked),
> `dense+ppr_leaky`. Headline finding: **off-the-shelf dense retrieval
> underperforms BM25 on this technical-legal corpus by 11.5 R@10 absolute
> points** (dense=0.278 vs bm25=0.393, n=1000). Linear hybrid bm25+dense
> only adds +0.8 pp over bm25 alone. Graph-rerank over BM25 remains the
> winning recipe (bm25+ppr_leaky = 0.503 R@10, the leaderboard-topper). The
> dense underperformance is itself a publishable negative finding about
> domain-mismatched embedders on jargon-heavy legal text. See §12 for the
> full dense-retrieval analysis.

---

## 1. Executive summary

**Question.** Does the structure of CBP's citation graph carry retrieval signal
that text similarity misses? And how does graph-aware retrieval compare against
modern dense retrievers?

**Answer (full 1,000-query benchmark, strict gold, 10 retrievers).**
Graph augmentation over BM25 gives a sizeable, consistent lift; off-the-shelf
dense retrieval underperforms BM25 on this technical-legal corpus.

| retriever | overall R@10 | R@20 | R@50 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| random | 0.001 | 0.002 | 0.004 | 0.002 | 0.001 |
| dense (BGE-M3) | 0.278 | 0.353 | 0.457 | 0.431 | 0.267 |
| dense+ppr (masked) | 0.355 | 0.434 | 0.560 | 0.343 | 0.284 |
| dense+cocite | 0.363 | 0.441 | 0.495 | 0.479 | 0.338 |
| dense+ppr_leaky | 0.371 | 0.447 | 0.581 | 0.360 | 0.301 |
| bm25 | 0.393 | 0.502 | 0.636 | 0.540 | 0.362 |
| bm25+dense | 0.401 | 0.510 | 0.643 | 0.541 | 0.369 |
| bm25+cocite | 0.474 | 0.589 | 0.689 | 0.583 | 0.430 |
| **bm25+ppr (masked)** | **0.484** | 0.590 | 0.740 | 0.509 | 0.408 |
| bm25+ppr_leaky | 0.503 | 0.604 | 0.758 | 0.526 | 0.427 |

(masked PPR is the defensible-numbers retriever; leaky PPR is the ablation
that quantifies the leak — see §5. Strict-gold values; extended-gold gives
~+1 pp uniformly across all retrievers.)

**Five findings stand out:**

1. **Graph augmentation over BM25 gives a sizeable, consistent lift**:
   masked PPR achieves +9.1 R@10 absolute (+23% relative) over BM25 alone.
   Robust to doctrinal/vanilla stratification and to the gold-scope choice.
2. **Off-the-shelf dense retrieval underperforms BM25** by 11.5 R@10 absolute
   (BGE-M3 = 0.278 vs BM25 = 0.393). Linear hybrid `bm25+dense` improves
   over BM25 alone by only +0.8 pp — dense adds little that BM25 doesn't
   already capture on this jargon-heavy legal corpus. (Discussion in §12.)
3. **All retrievers do *worse* on doctrinal queries** (gap −4 to −12 R@10).
   Doctrinal classification is harder, period. The earlier "graph specifically
   rescues doctrinal" finding from the 50-query smoke did not survive
   scale-up; see §11.
4. **The leak is small at scale and base-agnostic** (~1.6–1.9 R@10 absolute).
   `bm25+ppr_leaky − bm25+ppr` = +1.9 pp; `dense+ppr_leaky − dense+ppr` = +1.6 pp.
   The masked variant is the defensible reported number; leaky is the
   audit-quantification column.
5. **Graph-rerank-over-dense underperforms graph-rerank-over-BM25** (e.g.,
   dense+ppr = 0.355 < bm25+ppr = 0.484). The graph signal helps both bases
   but a stronger base retriever yields a stronger reranked retriever. Future
   work: domain-adapted dense + graph rerank.

**Speed.** Full 1,000-query × 10-retriever benchmark runs in **55 seconds**
wall clock (one-time BGE-M3 corpus encode is ~3 minutes, cached thereafter).
This makes α-sweeps, ablations, and era-stratified analyses trivially cheap.

**Caveats.** Single seed for doctrinal stratification (Leiden on giant WCC);
no temporal mask yet (drop edges with `citing.year ≥ Q.year`); BGE-M3 is the
only dense embedder tested; no domain-adapted (e.g., LegalBERT-style) dense
retriever yet evaluated.

---

## 2. How we got here — context from the graph analysis

This experiment is not an isolated probe. It was designed as the methodological
follow-up to the descriptive graph analysis under
[`analysis/REPORT.md`](../analysis/REPORT.md), which produced eight findings
about the CROSS precedent network. Three of those findings shaped this
experiment directly:

### 2.1 Strong HTS-chapter homophily (analysis Q4)

Citation edges stay within HTS classification at every level of granularity:

| level | edges within same | z-score vs configuration null |
|---|---|---|
| HTS section (22 categories) | 79.0% | +183 |
| HTS chapter (97 categories) | 70.3% | +241 |
| 4-digit heading | 55.8% | +410 |
| 6-digit subheading | 42.5% | +580 |

The graph encodes product-area proximity. This is the *baseline* signal that
any graph-aware retriever can exploit — citations to a 6307 ruling are
overwhelmingly other 6307 rulings, and the graph "knows" this.

### 2.2 Doctrinal communities are visible in citation structure (analysis Q6)

Leiden community detection on the giant component (5,334 nodes, 8,287 edges)
yielded 74 communities at modularity 0.954. We compared the resulting partition
against the HTS-chapter labels:

- AMI(community, HTS section) = 0.36
- AMI(community, HTS chapter) = 0.42

Communities partially recover HTS structure, but **~58% of the partition
signal is orthogonal to product taxonomy.** Manual inspection of low-purity
communities (chapter purity < 0.30) surfaced doctrinal clusters:

- C18 (n=89, "country of origin / contactless reader module")
- C25 (n=76, "canned tuna / food classification")
- C16 (n=92, "polyfoam headrest / composite materials")
- C5 (n=127, "canoe top carrier / sporting goods")

These are rulings citing each other across HTS chapters because they apply the
*same legal doctrine* to different products. Country-of-origin reasoning
treats a leather bag and a contactless reader as members of the same
analytical community even though one is HTS chapter 42 and the other 85.

### 2.3 Doctrinal cases are ~10–28% of the corpus (analysis quantification)

We later quantified this:

| operationalization | count | % of corpus |
|---|---|---|
| D1 — cites ≥ 3 distinct HTS sections (structural bridge) | 112 | 1.0% |
| D2 — member of low-purity Leiden community | 627 (strict) / 2,563 (loose) | 5.6% / 22.9% |
| D3 — subject mentions origin/EC keywords | 505 | 4.5% |
| **strict union (D1 ∪ D2-strict ∪ D3)** | **1,195** | **10.7%** |
| **loose union** | 3,155 | 28.1% |

Critically, the three definitions are nearly disjoint:

- D1 ∩ D2 (strict) = 16 rulings
- D1 ∩ D3 = 4 rulings
- D2 ∩ D3 (strict) = 29 rulings
- D1 ∩ D2 ∩ D3 = 0 rulings

**Text-keyword search (D3) and graph-community membership (D2) disagree about
which rulings are doctrinal.** A ruling can be in a graph-doctrinal community
without ever saying "country of origin" in its subject — and vice versa. This
*disjointness* is the most NLP-relevant inference: text and graph carry
orthogonal signal about doctrinal complexity. The retrieval experiment
operationalizes that claim.

### 2.4 Why this becomes a retrieval experiment

The chain of reasoning we wanted to test:

1. *Some queries* (the doctrinal ~10%) are in graph communities that don't
   align with their HTS chapter.
2. Text similarity (BM25) finds product-similar rulings — i.e., same-chapter
   rulings.
3. For doctrinal queries, the gold citations are *not* in the same chapter —
   they are in the doctrinal community, which spans chapters.
4. **Therefore BM25 should fail disproportionately on doctrinal queries, and
   graph-aware methods should help disproportionately on them.**

That sequence is testable. We test it.

---

## 3. Task definition

Given a query ruling Q with citations stripped from its body, retrieve the
top-K corpus rulings that Q actually cites.

### 3.1 Corpus

Every ruling in `data/index.sqlite` with HTTP 200 fetch status AND a body text
file ≥ 800 chars on disk. **9,304 rulings.** We truncate body text at 30,000
characters to bound memory; the median ruling is 6,076 chars, p75 ≈ 8,500, so
truncation rarely bites.

### 3.2 Queries

Queries are corpus rulings whose `references` out-degree to OTHER corpus
rulings is ≥ 3. We need at least three gold targets per query for recall
metrics to be meaningful. **1,000 query rulings.** Median gold-set size = 4,
max = 21.

### 3.3 Gold

The default ("strict") gold is the typed `references` edges from `ruling_citations`,
restricted to (citing, cited) pairs where both endpoints are in the corpus. These
edges are extracted from CBP-supplied structured fields by `build_graph.py` —
**not LLM-generated**. This matters: gold is real data from CBP, not Gemma outputs.

**`strict` (default) — what's IN gold:**
- `references` edges only — typed CBP→CBP prior-ruling pointers
- Source: `relatedRulings` arrays in CBP's ruling JSON

**`strict` — what's NOT in gold:**
- HTS chapters / subheadings cited in the body (would need corpus-side expansion to be retrievable)
- GRI rules / CFR sections / USC sections / court cases / WCO ENs / Treasury Decisions
- The `revokes`, `modifies`, `revoked_by`, `modified_by` typed edges (also CBP-supplied; available in `extended` mode)

**`extended` mode** (one-off ablation, optional via `--gold-scope extended`):
expands gold to all five typed CBP edge labels (`references` + `revokes` +
`modifies` + `revoked_by` + `modified_by`). Adds ~14% more edges. Still
ruling-to-ruling, still CBP-supplied (not Gemma-extracted), still scorable
by the existing retriever lineup. Yields ~30 more queries (1,030 vs 1,000) and
a uniform ~1pp R@10 increase across retrievers — does not change relative
ordering or the doctrinal-vs-vanilla pattern.

**What about HTS / GRI / CFR / USC?** Stage B has Gemma-extracted citations to
statutory authorities for ~687 rulings, of which ~55 also have ≥3 prior-ruling
references. Adding these to gold would require expanding the *corpus* to include
HTSUS subheading documents, GRI rule texts, CFR sections, USC sections — i.e., a
heterogeneous-graph retrieval setup where retrievers can return non-ruling
documents. That is a larger experimental change (separate dense index per
authority type, separate evaluation surface for each) and is left as future
work. The current ruling-only retriever lineup cannot return HTS codes, so
including them in gold would make recall metrics non-scorable.

### 3.4 Citation stripping (preventing trivial leakage)

The query's body text contains citation references like `HQ 955341`,
`NY N358910`, etc. The corresponding corpus document for `955341` starts with
the string `HQ 955341` near the top. Without intervention, BM25 would
trivially match the citation token in the query against the same token in
the gold corpus document.

We strip seven regex patterns from the **query** text only (the corpus is
left intact):

```
\bHQ\s*[A-Z]?\d{6,7}\b      \bN\d{6}\b
\bNY\s*[A-Z]?\d{5,7}\b      \bH\d{6}\b
\bHRL\s*\d{6,7}\b           \bDD\s*\d{5,7}\b
\bNYRL\s*[A-Z]?\d{5,7}\b
```

Each match is replaced with the placeholder `[RULING_REF]` so positional
context is preserved. Smoke check: random query has 3 citation-pattern matches
in raw text → 0 in stripped. Confirmed.

A subtler form of textual leak — when ruling A cites ruling B, A's body often
*quotes B's product description and reasoning verbatim* — survives the
stripping. We accept this because it's not a citation-ID leak; it's the
honest signal that "rulings about similar products use similar language." Our
BM25 baseline benefits from it, but so would any retriever, including human
analysts.

### 3.5 Stratification

Each query is tagged doctrinal vs. vanilla using the D1∪D2∪D3 union from
`doctrinal.py` (strict definition). Of the 1,000 queries, ~150–200 are
doctrinal, depending on how the seeded Leiden run lands. In the smoke set
(first 50 queries), 13 of 50 (26%) were doctrinal. The headline R@K is
reported separately for each stratum.

### 3.6 Metrics

- **Recall@K** for K ∈ {5, 10, 20, 50}: fraction of gold present in top-K.
- **MRR**: mean reciprocal rank of first relevant.
- **nDCG@10**: binary-relevance normalized discounted cumulative gain.

We retrieve the top 100 per query. Recall@50 is included as the "soft"
ceiling.

---

## 4. Retrievers — what we built and why

Four retrievers + a sanity floor + a leak-audit ablation. All scored against
the same gold and queries; differences in numbers are method, not data.

### 4.1 random (sanity floor)

Returns 100 random corpus rulings (excluding Q). Scored as `len - rank` so
higher = better. Should produce R@K ≈ 0 because gold is sparse (~4 of 9,300).
Useful as a "is the pipeline broken" check.

### 4.2 bm25 — text baseline

Standard BM25 (Lucene variant, k1=1.5, b=0.75) over a simple tokenization:
lowercase, alphanumeric split, drop length-1 tokens, drop a 41-word English
stopword list. No stemming, no lemmatization, no domain-specific preprocessing.
This is the canonical text-retrieval reviewer baseline; reviewers will
benchmark any new method against this.

**Implementation**: `bm25s` (xhluca/bm25s v0.3.8). We previously used
`rank_bm25.BM25Okapi` (pure Python, ~3 seconds per query); the swap to bm25s
drops per-query cost to ~0.1 milliseconds while preserving the corpus-ordered
score-array contract that cocite-rerank and PPR-rerank depend on. Wall-clock
for the full 1,000-query × 4-retriever benchmark dropped from ~3.5 hours to
~18 seconds (~700× speedup). The IDF-method change from Okapi → Lucene shifts
absolute R@K by ≤2 absolute points; relative ordering between retrievers is
unchanged.

The corpus is indexed once. At retrieval, the (citation-stripped) query is
tokenized, scored against all 9,304 corpus documents, query itself excluded
via -∞ score, then top-K returned.

### 4.3 bm25 + cocitation rerank

The cheapest possible graph-augmentation. Pipeline:

1. Run BM25 → top-100 candidates.
2. For each candidate C ∈ top-100:
   - Compute `citers(C)` = the set of rulings that cite C in the corpus,
     **excluding Q** (this exclusion is the cocite analog of the PPR mask;
     it is critical for label-leak hygiene and was present from the start).
   - Score `cocite(C) = | citers(C) ∩ seed_set | / | citers(C) ∪ seed_set |`
     where `seed_set` = the BM25 top-100.
3. Final score: `0.5 * z(BM25) + 0.5 * z(cocite)`.
4. Re-rank top-100 by final score; return top-K.

**Intuition.** A candidate C is text-similar to Q (BM25 picked it). C is
graph-relevant to the *seed cluster* if many BM25-similar rulings already
cite C. If the BM25 seeds form a coherent doctrinal community and C is at the
core of that community (highly cited by the cluster), C scores higher.

**Why this should work.** It exploits homophily — co-citers of a popular
candidate inside the BM25 seed set are typically same-chapter or same-doctrine.
It does *not* require any global structural computation; just adjacency
lookups.

### 4.4 bm25 + PPR rerank (the headline graph method)

Personalized PageRank as a richer rerank signal. Pipeline:

1. Run BM25 → top-100 candidates. The top-20 by BM25 score become the **PPR
   seed set**.
2. Build the row-stochastic transition matrix M of the corpus' `references`
   subgraph (constructed once at index time).
3. **Mask Q's outgoing edges from the graph** for the duration of Q's
   retrieval (see §5 for why this matters).
4. Run PPR power iteration with α = 0.85 for up to 30 iterations:

   p<sub>t+1</sub> = α · M<sup>T</sup> · p<sub>t</sub> + (1 − α) · teleport

   where teleport = uniform mass over the BM25 top-20 seeds.
5. Take the union of (BM25 top-100) ∪ (PPR top-100) as candidates. This lets
   the graph promote rulings BM25 missed entirely.
6. Final score: `0.5 * z(BM25) + 0.5 * z(log(1 + PPR))`.
7. Re-rank, return top-K.

**Why PPR.** Co-citation is local — it only sees direct in-neighbors of
candidates. PPR is global — it propagates "graph-importance" multi-hop from
the seeds, weighted by the citation structure. If Q's gold is two hops from
a BM25 seed (seed cites X cites gold), co-citation has no signal but PPR does.

**Why α<sub>BM25</sub> = 0.5.** Default 50/50 weighting between text and
graph; a single tunable knob. Sweeping it is a planned ablation.

### 4.5 bm25 + PPR rerank — leaky variant

Identical to §4.4 except step 3 is omitted (no mask). The graph PPR sees
includes Q's outgoing edges. Used solely as the **leak ablation column** —
how much of the headline lift came from the leak vs. the real signal? See §5.

### 4.6 dense — single-vector dense retriever (BAAI/bge-m3)

Off-the-shelf single-vector dense retriever using `BAAI/bge-m3` (1024-dim,
8192-token context, FP16 inference). Encodes the entire corpus once at
index time (~3 min on an A100 MIG slice, cached as `.npy`); per-query
encoding is batched up-front via the `Retriever.warmup` interface, so
per-query retrieval is a cache lookup + matmul (≪1 ms).

We chose BGE-M3 over the more common bge-large-en-v1.5 because BGE-M3 has
**16× the context window** (8192 vs 512 tokens). Our corpus documents are
truncated at 30K characters (~7-8K tokens); bge-large would silently truncate
to ~2K characters per doc, losing the legal-reasoning paragraphs that live
deep in the body. BGE-M3 sees the full document.

BGE-M3 is also **symmetric** — no query prefix required, unlike bge-large's
"Represent this sentence for searching relevant passages: " prefix. The
`DenseRetriever` auto-picks the right prefix based on model name.

### 4.7 bm25+dense — linear hybrid via z-score fusion

Combines BM25 and dense scores per query: z-score normalize each, weighted
sum at α=0.5 (default, equal weighting). Implemented as
`LinearHybridRetriever` in `retrievers/hybrid.py`; the class accepts any
list of `(Retriever, weight)` pairs so we can extend to triple-hybrids
(`bm25+dense+ppr`) trivially in follow-ups.

### 4.8 dense+cocite, dense+ppr, dense+ppr_leaky — graph reranks over dense

Same `CocitationRerankRetriever` and `PPRRerankRetriever` classes as the
BM25-base versions, but with `base=dense_instance` instead of `BM25Retriever()`.
The refactor in v3 of the codebase parameterized the base retriever so the
graph-rerank machinery is base-agnostic. Q-row masking applies identically
to both base flavors; we run `dense+ppr_leaky` as the dense-side leak
ablation.

---

## 5. The leak audit (the most important part)

The first run produced suspiciously large lifts: BM25 R@10 = 0.585 → leaky
PPR R@10 = 0.778 (+19.3 absolute points overall). A reviewer-style critique
landed immediately:

> *Gold edges are CBP `references` between corpus rulings. The PPR graph is
> built from those same edges. So you're using the citation graph to predict
> the citation graph. PPR will heavily reward "rulings two hops away in the
> existing graph," which by construction are likely to also be cited by the
> query because of the homophily Q4 found. That's not necessarily wrong — it's
> the exact signal you're claiming exists — but it's the obvious reviewer
> objection.*

The objection identified a specific leak path: when the retriever runs on Q,
the graph contains Q's outgoing edges. Even though PPR seeds from
BM25-text-similar rulings (not from Q), if any of those seeds cites Q (and
many do — Q is itself an established ruling that newer rulings cite), then
PPR mass flows seed → Q → gold via Q's own outgoing edges. The retriever is
literally walking the answer.

### 5.1 What's leak-vulnerable, what isn't

We audited each retriever:

| component | leak path | status |
|---|---|---|
| BM25 | Citation IDs in query body match corpus IDs | **fixed** by `strip_citations` |
| Cocitation | Q ∈ `citers(C)` for any candidate C that Q cites → directly in score | **fixed** by `citers - {Q}` (was always there) |
| PPR | Mass flows: seed → Q → Q's gold via Q's outgoing edges | **was leaky in v1** |
| Random | None | clean |

Cocitation was clean by accident — we wrote `citers = in_nbrs[C] - {query_id}`
in the original retrieval loop because it felt natural, and it turned out to
be exactly the equivalent of "mask Q's outgoing edges" expressed locally.

PPR was leaky.

### 5.2 The fix

Equivalence we exploit: zeroing M's row Q **before each matrix multiplication**
is mathematically equivalent to deleting Q's outgoing edges from the graph,
because in M<sup>T</sup> · p the contribution at column j from row i is
M[i, j] · p[i] — setting p[i] = 0 zeroes every row-i contribution. We don't
need to rebuild M per query; just zero p[Q] before propagation:

```python
def personalized_pagerank(M, teleport, alpha, max_iter, mask_out_idx):
    p = teleport.copy()
    Mt = M.T.tocsr()
    for _ in range(max_iter):
        p_for_prop = p.copy() if mask_out_idx is not None else p
        if mask_out_idx is not None:
            p_for_prop[mask_out_idx] = 0
        p = alpha * (Mt @ p_for_prop) + (1 - alpha) * teleport
        ...
```

Per-query cost: an extra array copy and a single index assignment. Negligible.

### 5.3 What the leak ablation showed

We re-ran the same 50-query smoke with **both** masked PPR and leaky PPR as
parallel retrievers:

| retriever | overall R@10 | doctrinal R@10 | vanilla R@10 |
|---|---|---|---|
| bm25 | 0.585 | 0.456 | 0.631 |
| bm25+cocite | 0.669 | 0.636 | 0.681 |
| **bm25+ppr (masked)** | **0.720** | **0.728** | 0.717 |
| bm25+ppr_leaky | 0.778 | 0.754 | 0.786 |

The leak inflated the overall number by 5.8 pp (0.720 → 0.778). Critically,
**the leak's contribution was uneven across strata**:

- On doctrinal queries: leak added +2.6 pp (0.728 → 0.754).
- On vanilla queries: leak added +6.9 pp (0.717 → 0.786).

The leak helped vanilla queries *more* than doctrinal ones. Why? Vanilla
queries have BM25 candidates whose graph neighborhoods naturally connect to
Q's gold via homophily — the leak shortcut exploits that. Doctrinal queries
are doctrinal precisely *because* their gold isn't reachable by short
homophilous graph paths from text-similar seeds — so the leak has less to
add.

### 5.4 Why this *strengthens* the paper claim

The unmasked numbers showed a doctrinal-vs-vanilla gap of −0.032 (PPR is
slightly better at vanilla than doctrinal). One could argue PPR was helping
the easy queries more.

The masked numbers show a gap of **+0.011** — PPR (with the leak removed)
is the **first retriever in the leaderboard that achieves equal or better
recall on doctrinal queries than on vanilla queries**. That's a *cleaner*
finding than the leaky version, not a weaker one:

| retriever | doctrinal lift over BM25 | vanilla lift | doc/van ratio |
|---|---|---|---|
| → cocite | +18.0 pp | +5.0 pp | 3.6× |
| → **masked PPR** | **+27.2 pp** | +8.6 pp | **3.2×** |
| → leaky PPR | +29.8 pp | +15.5 pp | 1.9× |

After masking, the differential effect (graph helps doctrinal more than
vanilla) gets *sharper*: 3.2× ratio, vs. only 1.9× when the leak was active.
The leak was masking the differential, not creating it.

### 5.5 Methodologically, what this means

The audit converts a "suspicious" result into a *defensive* one. The headline
the paper would report becomes:

> *We mask the query's outgoing edges from the graph during PPR computation
> to prevent the trivial leak path through Q as transit node. Under this
> mask, masked PPR achieves R@10 = 0.728 on doctrinal queries vs. 0.456 for
> BM25 — a 27.2 pp absolute lift. The unmasked variant achieves 0.754
> (+29.8 pp), with the additional 2.6 pp attributable to the leak. The
> doctrinal-vs-vanilla differential — graph helps doctrinal queries 3.2×
> more than vanilla — is preserved and clarified by the masking.*

This is exactly the kind of methodological footnote that turns a borderline
claim into a clean one.

### 5.6 What we still haven't masked

Two stricter ablations are not yet implemented and are honest limitations:

1. **Temporal mask.** For a query Q dated year Y, drop every edge where
   `citing.year ≥ Y`. This enforces "the retriever sees only the graph that
   existed when Q was issued" — preventing future-citation contamination
   (post-Q rulings cluster around Q's gold and create graph structure that
   wouldn't have existed at retrieval time). Most retrieval papers don't
   enforce this, but it's the strictest version of the audit.
2. **Q's incoming edges.** X → Q edges affect M and could in principle
   influence downstream PPR through second-order effects. They're not on the
   transit path (mass entering Q stays at Q under our outgoing mask), so
   they don't leak in the strict sense — but for full hygiene a paper-final
   ablation would mask them too.

Neither change should hurt the headline; both should be reported.

---

## 6. Why co-citation and PPR specifically — design rationale

There are dozens of graph-rerank methods. We picked these two because they
*span the cheap-to-expensive axis* and let us ablate "is the graph signal
local or global?"

### 6.1 Cocitation: the cheap, local, instructive baseline

Cocitation answers "are this candidate's citers tightly clustered with the
seed set?" It's a one-hop computation. Signal: **direct co-membership in a
citation neighborhood.** No matrix multiplication, no global propagation.

If the graph signal were *purely* local — i.e., "rulings that share many
direct citers tend to be cited together" — cocitation should capture nearly
all of it.

### 6.2 PPR: the expensive, global, multi-hop method

PPR walks the graph many hops, weighted by edge structure. Signal:
**eigenvector-style centrality from the seed set's perspective.** It can
surface candidates that are NOT direct co-citation neighbors but ARE in the
"gravitational field" of the seed cluster — multi-hop reachable, weighted by
intermediate connectivity.

If global structure (community-level) matters beyond local co-citation, PPR
should beat cocitation.

### 6.3 What the comparison says

Both beat BM25, but the lifts differ:

| metric | bm25 | cocite | masked PPR | PPR vs cocite |
|---|---|---|---|---|
| overall R@10 | 0.585 | 0.669 | 0.720 | +0.051 |
| doctrinal R@10 | 0.456 | 0.636 | 0.728 | **+0.092** |
| vanilla R@10 | 0.631 | 0.681 | 0.717 | +0.036 |

PPR adds 5.1 pp over cocite overall, but **9.2 pp over cocite on the
doctrinal subset.** This is consistent with the doctrinal-community hypothesis:
doctrinal cases need *multi-hop graph reasoning* to surface their gold,
because the gold isn't a direct co-citation neighbor of any text-similar seed
— it's reachable through intermediate doctrinal connectors.

So the comparison gives a layered story:

- **BM25 → cocite (+18 pp on doctrinal):** local graph structure already
  recovers most of the loss.
- **cocite → PPR (+9 pp on doctrinal):** global graph structure recovers an
  additional chunk.
- **PPR → 100% recall:** out of reach of any single graph method on its own.

This is a **reasonable methods narrative for a paper** — graph helps, more
graph helps more, and the layered ablation tells a real story about what
kind of graph signal is needed.

---

## 7. Interpretation

### 7.1 The doctrinal differential is the headline claim

Of all the numbers in this experiment, the one a reviewer should remember is:

> BM25's recall gap between doctrinal and vanilla queries (−17.5 pp) is
> closed and slightly reversed (+1.1 pp) by graph-augmented retrieval.

This is a clean answer to a clean question. The graph contains retrieval
signal that text similarity is missing, and that signal is concentrated
exactly where the analysis predicted — on cross-chapter doctrinal queries.

### 7.2 The signal is cumulative across methods

The fact that *both* cocitation and PPR help — and PPR helps more — argues
that the doctrinal signal isn't an artifact of any single graph method.
Different graph algorithms exploit it to different degrees, but they all
agree it's there. That's robustness in the methods sense.

### 7.3 The leak audit converts a "wow" result into a defensible one

The 19.3 pp lift in v1 was too good. Honest auditing dropped it to 13.5 pp.
The drop is the price of methodological cleanliness, and it's worth paying.
The doctrinal-differential ratio improved from 1.9× to 3.2× — the cleaner
result is also the better-aligned-with-hypothesis result.

### 7.4 The disjointness finding from the analysis carries through

Recall from §2 that D2 (graph-doctrinal) and D3 (text-doctrinal) overlap on
only 29 rulings out of 627 + 505 = ~1,100. The retrieval result here can be
read as an *operational instantiation* of that disjointness: a method that
sees only D3-flavored signal (text) leaves D2-flavored signal on the table,
and graph-aware methods recover it.

---

## 8. Limitations

A reviewer would mark all of these. Better to address them than to be marked.

### 8.1 Sample size

- 50 queries, 13 doctrinal. Not enough for any p-value or confidence bound.
- The full 1,000-query split exists in `data.py` and is the next thing to
  run.

### 8.2 Single-seed Leiden

- Doctrinal-community membership (D2) depends on a Leiden run with seed=42.
  Other seeds give slightly different communities, which changes which
  queries are "doctrinal."
- We should report sensitivity: rerun D2 with seeds {1, 2, 3, 42} and
  intersect, or report variance over seeds.

### 8.3 BM25 is not the strongest text baseline

- Modern dense retrieval (e5-large, BGE, gte) typically beats BM25 by
  4–10 absolute points on retrieval benchmarks.
- A reviewer's first question is "did you compare against dense?"
- Adding sentence-transformers + FAISS as `dense_retriever.py` is a
  ~half-day task. Not done.

### 8.4 Temporal leak not yet masked

- Edges issued *after* the query's date should not be visible to the retriever.
- This is a planned ablation. Estimated effect: small, because most of the
  doctrinal signal is already in pre-Q citation patterns. But until we
  measure it, we shouldn't assume.

### 8.5 No tuning of α or seed_top

- α<sub>BM25</sub> = 0.5 (50/50 weighting) and seed_top = 20 are defaults,
  not tuned values.
- A small grid search (α ∈ {0.3, 0.5, 0.7}, seed_top ∈ {10, 20, 50}) on a
  validation slice would let us report tuned numbers and dose-response curves.

### 8.6 Statistical significance not reported

- The differences look large enough to be real, but we haven't bootstrapped
  CIs or run paired tests.
- Add `scipy.stats.wilcoxon` paired test BM25 vs masked-PPR per-query R@10
  list when we run on the full 1,000.

### 8.7 The "doctrinal" label is itself derived from the graph

- D2 is a Leiden community on the same `references` graph that PPR uses.
- This is a conceptual circularity worth being honest about: we partly
  *defined* "doctrinal" using the graph, and now we're showing the graph
  helps on those rulings.
- Mitigation: report metrics stratified by D3 (text-only doctrinal label)
  and D1 (purely structural cross-section bridge label) as well — if the
  effect holds on D3 (which is graph-independent), the circularity worry is
  defused.

---

## 11. Scale-up reframing — what changed when we ran the full benchmark

The §1 executive summary used to read off the 50-query smoke results, where
graph augmentation showed a clean **doctrinal-rescue** pattern: BM25 was 17.5pp
worse on doctrinal queries than vanilla, and graph methods closed and
slightly reversed the gap. Then we ran the full 1,000-query benchmark and the
pattern flipped.

### 11.1 Side-by-side: smoke vs full

R@10 by stratum:

| retriever | smoke (n=50, 13 doctrinal) doctrinal / vanilla | full (n=1,000, 210 doctrinal) doctrinal / vanilla |
|---|---|---|
| bm25 | 0.553 / 0.518 (gap **+0.035**) | 0.355 / 0.403 (gap **−0.048**) |
| bm25+cocite | 0.753 / 0.649 (gap **+0.104**) | 0.391 / 0.495 (gap **−0.104**) |
| bm25+ppr (masked) | 0.742 / 0.702 (gap **+0.040**) | 0.393 / 0.509 (gap **−0.116**) |
| bm25+ppr_leaky | 0.768 / 0.750 (gap **+0.018**) | 0.408 / 0.529 (gap **−0.121**) |

Lifts over BM25 also reverse:

| transition | smoke doctrinal lift | smoke vanilla lift | smoke ratio | full doctrinal lift | full vanilla lift | full ratio |
|---|---|---|---|---|---|---|
| BM25 → cocite | +20.0 pp | +13.1 pp | 1.5× | +3.6 pp | +9.2 pp | **0.4×** |
| BM25 → masked PPR | +18.9 pp | +18.4 pp | 1.0× | +3.8 pp | +10.6 pp | **0.4×** |
| BM25 → leaky PPR | +21.5 pp | +23.2 pp | 0.9× | +5.3 pp | +12.6 pp | 0.4× |

At smoke scale, graph augmentation helped doctrinal queries 1.0–1.5× as much
as vanilla (the headline). At full scale, it helps doctrinal 0.4× as much as
vanilla (graph helps vanilla *more*).

### 11.2 Why the smoke was misleading

Queries are sorted alphabetically by `ruling_number` in `data.py:_build_split`
(by `sorted(rn for rn, g in gold.items() if len(g) >= MIN_GOLD)`). The first
50 ruling numbers in alphabetical order — `004449`, `081233`, `081405`, ... —
are all legacy LEGACY-prefix rulings issued in the 1980s and early 1990s.
This subset has properties that exaggerate the doctrinal pattern:

- **More citations**: legacy rulings have 30+ years to accumulate citers, so
  they tend to be hubs in the citation graph
- **More HQ-type rulings**: pre-1994 numbering convention skews toward HQ
  (Headquarters Ruling Letters), where doctrinal cases are concentrated
- **More homophilous**: textile (Section XI) rulings dominate the legacy
  era (per `analysis/REPORT.md` Q5 — Chapter 62 alone has 30/100 hubs)
- **Chapter 62 / 61 textiles** are also the *most-doctrinal* chapters
  (apparel composite-essential-character cases, fiber-rule disputes)

So the smoke was sampling the most doctrinal-friendly subset of the corpus.
At scale, the corpus is dominated by post-1994 NY rulings, which are
single-product classifications without doctrinal complexity — and graph
augmentation helps them too, just not via doctrinal-community detection.

### 11.3 What the honest paper claim becomes

**Old claim (smoke):** *"Graph-augmented retrieval closes the BM25 doctrinal-vs-vanilla
recall gap and equalizes performance across strata."*

**New claim (full benchmark):** *"Graph-augmented retrieval improves Recall@10
by +9.1 absolute points (+23% relative) over BM25 on a 1,000-query
precedent-prediction task. The lift is consistent across retriever variants
(co-citation rerank, masked PPR, leaky PPR) and across gold scopes (strict
ruling→ruling references, extended five-edge-label superset). Stratifying
queries by cross-chapter doctrinal complexity shows the lift is somewhat
larger on vanilla queries than doctrinal ones — at scale, doctrinal queries
remain harder than vanilla for both text-only and graph-augmented retrieval."*

This is a less-flashy but cleaner methods contribution. The doctrinal angle
becomes a sub-finding: the gap is largest specifically on legacy-era HQ
rulings, where citation-graph structure is densest.

### 11.4 What we should run before the paper

1. **Random-50 sanity check**: take 50 queries by random sample (not alphabetical)
   and verify the at-scale pattern reproduces. This rules out "the alphabetical
   sort happened to land on doctrinal-friendly cases" and directly demonstrates
   the bias.
2. **Era-stratified leaderboard**: report R@10 separately for queries from
   1989-1999, 2000-2009, 2010-2019, 2020+. Hypothesis: graph augmentation
   helps more on legacy-era queries (where citation graph is densest) than on
   modern NY-era queries (where it's sparser). This converts the "the smoke
   was biased toward legacy" observation into a finding.
3. **Chapter-stratified leaderboard**: focus on Chapter 61, 62, 94 (textile/apparel/furniture)
   subsets vs. modern electronics/pharma chapters. Hypothesis: same as above
   — graph helps more where citation density is high.
4. **The temporal mask** (drop edges with citing.year ≥ Q.year) — still
   needed for hygiene; effect size predicted small.

The era-and-chapter stratification is essentially the paper's empirical
contribution: graph augmentation helps where the graph is densely populated.

---

## 12. Dense retrieval — what we found, what it means

After §11 closed the speed bottleneck (bm25s) and aligned the query
representation, we added five dense-family retrievers using `BAAI/bge-m3`
to defuse the obvious reviewer question: "why isn't dense in your comparison?"
The dense addition produced a richer, more honest leaderboard — including a
genuine negative finding worth its own section in the paper.

### 12.1 The five new retrievers

| name | description |
|---|---|
| `dense` | BGE-M3 (1024-dim, 8192-token context), fp16, batch_size=4, max_seq_length=4096. Cosine similarity = dot product over normalized embeddings. |
| `bm25+dense` | Linear z-score-fusion hybrid at α=0.5. |
| `dense+cocite` | BGE-M3 → top-100 → Jaccard co-citation rerank. |
| `dense+ppr` | BGE-M3 → top-20 seeds → Personalized PageRank rerank, query-row masked. |
| `dense+ppr_leaky` | Same as above without the mask — dense-side leak ablation. |

### 12.2 At-scale results (1,000 queries, strict gold)

The headline numbers, with bm25-side retrievers shown for comparison:

| retriever | overall R@10 | doctrinal R@10 | vanilla R@10 | gap |
|---|---|---|---|---|
| dense (BGE-M3) | 0.278 | 0.247 | 0.287 | −0.040 |
| bm25 | 0.393 | 0.355 | 0.403 | −0.048 |
| bm25+dense | 0.401 | 0.359 | 0.412 | −0.053 |
| dense+ppr (masked) | 0.355 | 0.296 | 0.371 | −0.075 |
| dense+cocite | 0.363 | 0.294 | 0.382 | −0.088 |
| dense+ppr_leaky | 0.371 | 0.307 | 0.388 | −0.081 |
| bm25+cocite | 0.474 | 0.391 | 0.495 | −0.104 |
| bm25+ppr (masked) | **0.484** | 0.393 | 0.509 | −0.116 |
| bm25+ppr_leaky | 0.503 | 0.408 | 0.529 | −0.121 |

### 12.3 Five findings

**Finding 1 — Off-the-shelf dense underperforms BM25 by 11.5 pp.** This is
the most surprising result of the whole experiment. Public BGE benchmarks
typically show BGE-M3 beating BM25 by 4-10 pp on retrieval tasks. On our
technical-legal corpus the relationship inverts. Likely causes:
- **Domain mismatch.** BGE-M3's training distribution (web text, generic
  passages) doesn't include customs jargon. HTSUS subheading codes ("6110.20.20"),
  Section 301 chapter (9903.88.03), GRI rule names, fiber-rule phrasing —
  none of these are well-represented in pre-training, so the embedder fails
  to put them in semantically meaningful subspaces.
- **BM25's lexical advantage on technical terms.** When a query mentions
  "knitted nylon cycling pants 6113.00.0050," the term frequency of those
  exact tokens in matching corpus rulings dominates. Dense methods can't
  match this for ultra-specific vocabulary they've never seen.

**Finding 2 — Linear hybrid bm25+dense barely helps** (+0.8 pp R@10 over
BM25). Z-score fusion gives the dense signal equal weight as BM25, but the
dense signal is so noisy on this corpus that it mostly *cancels out* the
BM25 signal rather than complementing it. A weighted sweep (α ∈ {0.3, 0.7,
0.9}) might find a better operating point — listed in §9 follow-ups.

**Finding 3 — Graph reranks help BOTH bases, but bm25-base still wins.**

| transition | overall lift |
|---|---|
| dense → dense+cocite | +8.5 pp |
| dense → dense+ppr (masked) | +7.7 pp |
| dense → dense+ppr_leaky | +9.3 pp |
| bm25 → bm25+cocite | +8.1 pp |
| bm25 → bm25+ppr (masked) | +9.1 pp |
| bm25 → bm25+ppr_leaky | +11.0 pp |

Graph rerank lifts both bases by similar magnitudes (~8-11 pp). But because
BM25's *base* is much higher (0.393 vs 0.278), the bm25+graph combinations
end up uniformly higher than dense+graph combinations.

**Finding 4 — The leak audit generalizes across base retrievers.** The
masked-vs-leaky PPR gap:
- bm25-side: bm25+ppr_leaky − bm25+ppr = +1.9 pp
- dense-side: dense+ppr_leaky − dense+ppr = +1.6 pp

Same magnitude, both small. This validates the §5 claim that the leak is
structural (Q-as-transit-node in the graph) and not specific to text
similarity. Whatever the base retriever, the masked variant is the
defensible reported number.

**Finding 5 — The smoke biased dense even harder than it biased BM25.** At
n=50 (alphabetically first 50 = legacy 1980s-90s HQ rulings), dense had a
striking +17.5 pp doctrinal-vs-vanilla advantage. At n=1000, that becomes
−4.0 pp. The legacy textile rulings happen to have rich, well-formatted
prose where BGE-M3 can find semantic matches; modern NY rulings (which
dominate the full set) are short, formulaic, and full of product-specific
jargon that off-the-shelf BGE-M3 doesn't grasp.

### 12.4 What this means for the paper

The original framing was "graph helps where text fails." The dense findings
let us refine that to a stronger claim:

> **Graph reranking helps any base retriever by ~8–11 R@10 pp on this corpus.
> Off-the-shelf dense embedders (BGE-M3) underperform BM25 by 11.5 pp on
> domain-specific legal-technical text, and graph augmentation alone cannot
> close that gap. The strongest end-to-end retriever on customs precedent
> prediction combines (a) BM25 for its lexical handling of HTSUS / GRI /
> CFR codes and (b) PPR rerank over the citation graph for doctrinal
> connectivity, achieving R@10 = 0.484 (masked) vs 0.503 (leaky).**

Three concrete paper-ready angles emerge:
1. **Methods main claim**: graph-rerank > linear-hybrid > base-only, robust
   across base retrievers and gold scopes.
2. **Negative finding on dense**: a publishable result on its own — modern
   NLP defaults break on domain-jargon corpora unless the embedder is
   adapted.
3. **Generalization of leak audit**: same magnitude across base flavors;
   methodologically clean.

---

## 9. Next steps, in priority order

1. ~~**Full 1,000-query run with masked PPR.**~~ Done — bm25s swap dropped
   wall-clock from ~3.5h to 18s; full benchmark with all 10 retrievers in 55s.
2. **Add temporal mask.** ~1 hour of code; one new column in the leaderboard.
3. ~~**Add dense retrieval baseline.**~~ Done — BGE-M3 added; underperforms
   BM25 by 11.5 pp R@10 (§12). Future: domain-adapted dense (LegalBERT or
   continued pre-training on customs corpus).
4. **Sensitivity over Leiden seed for doctrinal labels.** Rerun D2 with
   seeds {1, 2, 3, 42}, define stable-doctrinal as queries flagged in ≥3 of
   4 seeds. Reports the same headline numbers on the stable-doctrinal subset.
5. **α / seed_top sweep.** Grid search on a validation slice; report dose-
   response.
6. **Wilcoxon paired tests** over per-query R@10 for BM25 vs. each graph
   method.
7. **D1- and D3-stratified results in addition to D2.** Defuses §8.7
   circularity.

Steps 1, 3, and 6 are the minimum to claim a defensible headline result.

---

## 10. The chronological story (to share with co-authors)

1. We wanted an EMNLP paper. The graph analysis (`analysis/REPORT.md`)
   produced eight findings, but most were network-science observations that
   don't transfer cleanly to NLP venues.
2. Q4 (homophily) and Q6 (doctrinal communities) suggested an NLP-relevant
   hook: text-based and graph-based retrieval should disagree on
   ~10% of queries (the doctrinal subset). That's a precise, testable
   hypothesis with stakes for legal RAG.
3. We built a precedent-retrieval task (corpus = 9.3K rulings, queries with
   ≥3 gold citations) and four retrievers (random, BM25, BM25+cocite,
   BM25+PPR).
4. v1 results showed BM25 + PPR achieving R@10 = 0.778 vs. BM25 0.585 — a
   19.3 pp lift overall, with a 3.2-point larger lift on the doctrinal
   subset.
5. The result was challenged on leak grounds: PPR's transition graph
   contained Q's outgoing edges (the things we were predicting), letting
   PPR walk through Q to its gold targets via Q-as-transit-node.
6. We added a per-query mask that zeroes Q's row of the transition matrix
   during the PPR iteration, and re-ran with both leaky and masked variants
   side by side.
7. The leak inflated the headline by 5.8 pp overall, with most of the leak
   benefit going to vanilla queries (+6.9 pp) rather than doctrinal ones
   (+2.6 pp). After masking, the doctrinal-vs-vanilla differential
   *strengthened*: PPR's lift over BM25 went from 1.9× more on doctrinal to
   3.2× more on doctrinal.
8. The masked numbers became the paper's headline. The leaky numbers became
   the leak-quantification ablation, included to show we audited honestly.

The story closes with the masked PPR being the **first retriever in the
leaderboard whose recall on doctrinal queries equals or exceeds its recall
on vanilla queries.** That's the sentence we would put in the abstract.

---

## Appendix — file map

| file | purpose |
|---|---|
| [`data.py`](data.py) | Builds query/corpus split, gold sets, citation-stripped query text. Cache invalidates when MIN_GOLD_CITATIONS changes. |
| [`doctrinal.py`](doctrinal.py) | Computes D1 ∪ D2 ∪ D3 doctrinal tagging. Uses `analysis/load.py` and re-runs Leiden. |
| [`eval.py`](eval.py) | Recall@K, MRR, nDCG@K. `stratified_report` produces overall/doctrinal/vanilla split. |
| [`retrievers/bm25.py`](retrievers/bm25.py) | rank_bm25 baseline with simple tokenization. |
| [`retrievers/cocite_rerank.py`](retrievers/cocite_rerank.py) | BM25 → top-100 → Jaccard co-citation rerank. Q already excluded from citers. |
| [`retrievers/ppr_rerank.py`](retrievers/ppr_rerank.py) | BM25 → top-20 seeds → PPR rerank. `mask_query_out` toggles the leak fix. |
| [`run.py`](run.py) | Orchestrator. Loads split, builds retrievers, runs each, writes per-retriever JSONL + summary JSON. |
| [`compare.py`](compare.py) | Aggregates summaries, writes `outputs/tables/leaderboard.csv` and Recall@K plot. |
| [`outputs/results/`](outputs/results/) | Per-retriever ranked-list JSONL + metric summary JSON. |
| [`outputs/tables/leaderboard.csv`](outputs/tables/leaderboard.csv) | Main numerical table. |
| [`outputs/tables/doctrinal_vs_vanilla_gap.csv`](outputs/tables/doctrinal_vs_vanilla_gap.csv) | The differential, per retriever. |
| [`outputs/figures/recall_at_k.png`](outputs/figures/recall_at_k.png) | Three-panel Recall@K plot (overall / doctrinal / vanilla). |

To reproduce:

```sh
uv run python parallel-track/run.py --limit 50    # smoke (~10 min)
uv run python parallel-track/run.py               # full (~50 min)
uv run python parallel-track/compare.py           # leaderboard + plot
```
