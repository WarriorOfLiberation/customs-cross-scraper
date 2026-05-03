# HPN — Method

A technical write-up of the Heterogeneous Precedent Network (HPN) retriever:
what problem we solved, how we approached it, and what we observed.
Structure: motivation, method, results.

---

## 1. Motivation

### 1.1 The problem

Customs classification is the task of assigning a Harmonized Tariff Schedule
of the United States (HTSUS) code to an imported product. Every commercial
shipment entering the United States has to be classified under one of
approximately 17,000 leaf codes in the HTSUS schedule, organized as a strict
hierarchy: a 2-digit chapter, a 4-digit heading, a 6-digit subheading
(internationally aligned), and an 8-digit code (the legal classification at
the U.S. tier). Customs and Border Protection (CBP) publishes binding ruling
letters that fix the classification of specific goods; these rulings, indexed
in the CROSS database, are the precedent corpus that classification analysts
work from.

The customer-facing question is straightforward: given a product description,
return the HTSUS code. The dominant approach today is to prompt a large
language model with the description plus retrieved authority (RAG); the
LLM produces a code as text. This is what the evaluation harness in
`eval/run.py` measures, and it is what most contemporary work — including
the recent ATLAS paper (a fine-tuned Llama-3.3-70B on this same corpus) —
treats as the headline metric.

That framing has a problem. LLM accuracy on this task is improving with
every model release. Frontier systems (Opus 4.7, GPT-5.5) given gold
references and 1M-token context already approach the saturation regime on
small evaluation sets. Any classification-accuracy headline anchored to a
specific model collapses on the next release.

We took the customer-facing question literally and reformulated it as
**retrieval**: given a product description, return a ranked list of
candidate HTSUS leaves; report Recall@K against the gold leaf. Two reasons
to prefer this framing as the paper's primary metric:

1. **Robustness to model progress.** A retrieval metric over a fixed
   candidate set with held-out gold does not move when the next frontier
   model ships.
2. **Match to deployment.** A customs broker reviewing a borderline
   classification wants a short list of candidate codes with supporting
   precedent, not a single LLM-generated answer with no shortlist.
   Retrieval is the right shape.

The headline retrieval metric we adopt is Recall@10 at the 8-digit level
(R@10/H8) — the gold code in the top-10 of the ranking — plus its H6 and H4
variants for hierarchical decomposition.

### 1.2 Why this retrieval task is hard

There are roughly 17,000 HTSUS leaves in the full schedule and about 2,500
distinct leaves that appear in our corpus. A standard text retriever (BM25
or off-the-shelf dense) treats each leaf as a document and ranks them
against the query. Three structural properties of the corpus, established
empirically in §6 of `REPORT.md`, make this hard for any text-only method:

**Long tail.** Of the 2,493 distinct leaves classified by some ruling in
the corpus, 76.7% have three or fewer rulings classified into them. Roughly
half (1,227 leaves) have exactly one example. Per-leaf prototype
representations — averaging the embeddings of rulings under each leaf —
are noisy for the bulk of leaves.

**Vocabulary mismatch.** Leaf descriptions are 5–10 token strings drawn
from a domain-specific vocabulary: "Pullovers, knitted: Of cotton: Other,"
"Other articles of apparel and clothing accessories: Of artificial
filaments." Queries are verbose product descriptions of about 1,000
characters: technical specifications, intended uses, materials,
manufacturing details. Median token-set overlap between a query and its
gold leaf description is **zero**; 58.4% of queries share no content
tokens at all. There is essentially no lexical signal connecting a query
to its gold leaf description.

**Graph cohesion.** Despite the lexical gap, two rulings that classify
into the same leaf share their citation neighborhoods 323× more than
random ruling pairs (mean Jaccard 0.10 vs 0.0003). This is the lever:
the precedent graph is informative about HTSUS classification even when
the leaf descriptions are not.

The signal we want to exploit is not in the leaf strings — it is in the
network of CBP rulings that have already classified things and the way
those rulings cite one another.

### 1.3 What's already on the table

The CBP CROSS corpus uniquely provides two structures that no general-purpose
retrieval benchmark has at this scale:

1. A **typed citation graph** of rulings — references, revokes, modifies,
   etc. — built from the CROSS API's structured fields, not LLM extraction.
   About 12,500 typed `references` edges over 9,300 rulings.
2. A **labeling function**: every ruling in the corpus carries the gold
   HTSUS leaf in its `tariffs[0]` field. No manual annotation, no LLM
   judgment — direct from CBP's API.

Together, these form a labeled bipartite layer that connects the precedent
network to the HTSUS taxonomy "for free." We have, in effect, ~9,000 query–
label training examples that already exist. The contribution is not new
data; it is a method that uses the data.

---

## 2. Method

### 2.1 The graph

The retrieval procedure operates on a single heterogeneous graph that
combines three node types and four edge classes:

**Nodes.** The graph has ~14,000 nodes drawn from four populations:

- *Ruling nodes* — the 9,304 corpus rulings (every CBP ruling we have
  full text for; same set as `parallel-track/data.py:Split`).
- *Leaf nodes* — the 2,493 distinct canonical 8-digit HTSUS codes that
  appear as `tariffs[0]` for some corpus ruling.
- *Subheading nodes* (H6) — the 1,610 distinct 6-digit prefixes derived
  from the leaf set.
- *Heading nodes* (H4) — the 681 distinct 4-digit prefixes.

Adding the H6 and H4 nodes is what makes the graph "heterogeneous"; the
alternative would be a bipartite ruling–leaf graph with no taxonomic
structure between leaves. The reason to include the internal taxonomy
nodes is discussed below in §2.4.

**Edges.** Four edge classes, each carrying a different kind of evidence:

- *Precedent edges* (ruling → ruling, directed) — copied verbatim from
  the existing typed `references` graph built by `build_graph.py`. ~12,500
  edges. These encode "ruling A cites ruling B as authority."
- *Classification edges* (ruling ↔ leaf, bidirectional) — for each ruling
  in the corpus with a parsable `tariffs[0]`, an edge to its leaf and back.
  ~17,800 edges (8,910 in each direction). These encode "this ruling
  classifies into this leaf."
- *Taxonomy edges, level 8↔6* (leaf ↔ subheading, bidirectional) — every
  leaf is connected to its 6-digit parent and back. ~5,000 edges.
- *Taxonomy edges, level 6↔4* (subheading ↔ heading, bidirectional) —
  ~3,200 edges.

The bidirectionality of the non-precedent edges is deliberate. Precedent
edges are inherently directional (citation is asymmetric), but the
classification and taxonomy relations are not — knowing that a leaf is
under a subheading is just as informative as knowing the subheading
contains the leaf. Bidirectional edges let the retrieval procedure spread
mass *up* from a leaf to its parent subheading and *down* from a subheading
to its sibling leaves, which is the smoothing behavior that the long-tail
problem requires.

Concretely, the input pipeline is:

```text
SQLite ──┬─► ruling.tariffs[0]         ──► classification edges
         └─► ruling_citations          ──► precedent edges
USITC reststop API ─► chapter JSON ──► leaf descriptions / taxonomy
```

The chapter JSON files are cached on disk (`data/bundles/.../hts_*.md` from
the original Stage-B pipeline plus our own fetch under
`parallel-track-HPN/.cache/hts_chapters/`), so the construction is fast and
reproducible.

### 2.2 Why retrieval over this graph, and why Personalized PageRank

We considered four families of methods for ranking leaves given a query
ruling, and chose Personalized PageRank (PPR) for reasons grounded in the
structure of the problem rather than convention.

**1. Local graph methods (1-hop, k-NN, co-citation).** The simplest option:
look up the query's BM25-similar rulings, take their classified leaves, and
vote. This works as a baseline but throws away medium-range signal —
specifically, the case where the query's seed rulings cite *other* rulings
that classify into the right leaf. Any local-only method has to choose a
hop budget; small budgets miss signal, large budgets flood with noise.
Co-citation and bibliographic coupling are also strictly local (one or two
hops) and don't naturally cross node types.

**2. Graph neural networks.** A GNN over this graph would in principle
learn to propagate signal across edge types. Two practical objections.
First, GNNs require labeled training data and a held-out split — the gold
labels in our corpus are exactly the edges we want to predict, so the
training set has to be carefully partitioned to avoid the same leak we
discuss in §2.6, which has not been a solved problem in legal-NLP work to
our knowledge. Second, GNNs add a hyperparameter sweep (architecture,
depth, hidden dim, dropout) that has to be defended in the paper. We
preferred a method with a single hyperparameter and no training.

**3. Node embeddings (DeepWalk, node2vec, GraphSAGE).** These bake the
graph topology into a fixed vector per node, then score by inner product.
The problem: the embedding is *shared across queries*. We want a
*per-query personalized* propagation — different queries have different
text-induced priors over the seed rulings, and the propagation should
reflect that. Embedding methods would lose this; we'd be back to ranking
by cosine similarity to a fixed leaf vector, which is exactly the
dense baseline we already report.

**4. Personalized PageRank.** Per-query personalized: the algorithm takes a
query-specific prior (the BM25 ranking) as the teleport vector. It
aggregates evidence from arbitrary-length paths weighted by a geometric
decay (the teleport parameter α controls the half-life of the path-length
distribution). It has *one* hyperparameter, fixed at 0.85 by convention
since the original PageRank paper. It requires no training data. It runs
in seconds per query at our scale. And — because every edge in the graph
is given equal weight before row normalization — there is no learned
weighting to defend.

PPR also has a cleaner mathematical correspondence to the problem. Under
the random-walk interpretation, the PPR score at a leaf node is the
expected fraction of time a walker, restarted at the BM25 seeds with
probability 1−α each step, spends at that leaf. That is a literal
quantification of "how much does the precedent neighborhood of the query
support classification into this leaf" — the same thing a customs analyst
does when they consult the corpus.

We considered three variants of PageRank-family methods specifically:

- *PageRank with uniform teleport.* Equivalent to global node centrality.
  Useless for retrieval — the ranking is the same for every query.
- *PPR with seed teleport.* What we use. Personalization to BM25 seeds.
- *Random walk with restart (RWR).* The same algorithm under a different
  name. We use "PPR" because it is the name most NLP/IR reviewers
  recognize in 2025.

We did *not* consider random walk variants with learned transition
probabilities or supervised PageRank because they reintroduce the training
problem we wanted to avoid.

### 2.3 The retrieval procedure

Per query, the procedure has three stages:

**Stage 1 — text-based seeding.** Score the corpus rulings with BM25 using
the same Lucene-variant index as `parallel-track/`. Take the top 100 rulings
by BM25 score, exclude the query itself, and put uniform mass on the top 20.
This gives a personalization vector concentrated on rulings that are
text-similar to the query.

We use BM25 for seeding rather than a dense encoder because (a) BM25 is the
canonical text baseline and produces a defensible prior with no training
dependency, (b) we already showed that off-the-shelf dense (BGE-M3)
underperforms BM25 on this corpus in `parallel-track/REPORT.md`, and
(c) the BM25 seeding is robust — even at modest top-K accuracy, the
neighborhoods of the seed rulings are collectively rich. Future work could
try dense seeding or hybrid seeding (the T2.1 item in `TODO.md`).

**Stage 2 — propagation.** Run PPR over the heterogeneous graph for up to
30 power-iteration steps with α=0.85, terminating when the L1 change
between iterations drops below 10⁻⁶. Each step does one sparse mat-vec
product against the transposed transition matrix and one re-normalization
to handle dangling rows.

The two design choices that matter here are (a) the bidirectional
classification and taxonomy edges, which let mass spread across the
heterogeneous structure (rulings → leaves → subheadings → sibling leaves),
and (b) the leak fix, described separately below.

**Stage 3 — leaf restriction.** After the PPR vector converges, we slice
out the leaf-block: the entries corresponding to leaf nodes only. These
are the HTSUS retrieval scores. Sort, take top-K, return.

The whole procedure costs ~6 ms per query on a single CPU core after the
graph is built. For 954 queries, the full sweep runs in about 6 seconds.

### 2.4 Why include the H4 and H6 internal nodes

We could have built a bipartite graph with only rulings and leaves, no
taxonomy nodes. The reason to include the internal nodes — and to make
their edges bidirectional — is *smoothing*.

Consider a query whose gold leaf has only one or two examples in the
corpus (the majority of leaves, by the long-tail finding). With no
taxonomy edges, PPR mass arriving at a sibling leaf via a different ruling
has no path to the gold leaf — they are siblings only by virtue of
sharing a 4- or 6-digit prefix, which is not encoded in the graph at all.
With bidirectional taxonomy edges, mass at the sibling leaf flows up to
the shared subheading or heading and back down to the gold leaf. The
geometric decay imposed by α means this round-trip is attenuated, so it
won't dominate over direct-path evidence — but it provides a non-zero
prior for thinly-precedented leaves that would otherwise score zero.

The four motivation analyses in §6 of `REPORT.md` are designed in part to
show why this is needed. The H4/H6 mass-distribution analysis confirms
that the internal taxonomy nodes do attract proportional mass under
uniform-teleport PageRank, validating the structural choice.

### 2.5 Why the masked variant is the headline

The query ruling lives in the same corpus as the candidates. There is a
single edge `(query → query's gold leaf)` in the graph. Without
modification, PPR mass flows from the query through this edge in one hop,
and the gold leaf wins by construction. This is a textbook information
leak when evaluating retrieval over the same graph that defines the gold
edges.

To prevent it, we mask the query node's outgoing contribution at every
PPR step. Algorithmically: before each propagation, copy the current PPR
vector and zero the entry corresponding to the query node. The masked
vector is what enters the next mat-vec multiplication. This is
mathematically equivalent to deleting all of the query's outgoing edges
in the transition matrix for the duration of the run, but it's cheaper to
implement as a vector mask than as an adjacency edit.

We report both variants — masked and leaky — to quantify the leak. The
leaky variant scores about 2.3 percentage points higher on R@10/H8. This
is real: paired Wilcoxon p-value below 10⁻⁵ when comparing the two on
per-query reciprocal rank. But the masked variant is the methodologically
correct number, and it is what we headline.

The leak observed here (2.3 pp) is much smaller than the 6 pp leak the
parallel-track ruling-retrieval experiment found, because the only
direct-leak path is the single classification edge from the query.
Indirect paths — through other rulings that legitimately classify into
the same leaf — are not leaks; they are the inductive bias the graph is
supposed to provide.

### 2.6 Per-level evaluation

We evaluate at three hierarchical levels: H4 (heading), H6 (subheading),
H8 (the legal classification). Given a top-K ranking of leaves, a
"hit at level L" means *any* leaf in the top-K shares its first L digits
with the gold leaf. Recall@K at level L is the fraction of queries with
a hit at level L; mean reciprocal rank uses the rank of the first such
match.

The reason to report per-level rather than just H8 is that the relative
contribution of graph signal at each level is itself a finding. A retriever
that hits H4 but misses H8 has correctly identified the chapter — a
useful intermediate output for downstream LLM-constrained generation
(the T2.2 punchline).

### 2.7 The complete algorithm in pseudocode

```text
ONE-TIME (in index()):
  ─ Build heterogeneous graph (V, E):
      V = R ∪ L ∪ H6 ∪ H4
      E = precedent ∪ classification ∪ taxonomy
  ─ Build row-stochastic transition matrix M from E.
  ─ Build BM25 index over R using the parallel-track corpus text.

PER QUERY q with text x_q:
  1.  Score corpus rulings with BM25 over x_q. Mask q's own row.
  2.  Identify the top-100 BM25 rulings; restrict to top-20 as seeds.
  3.  Build personalization vector p₀:
          uniform mass on the top-20 seeds; zero elsewhere; zero on q.
  4.  Initialize p ← p₀.
  5.  Repeat for up to 30 iterations:
          Make a copy p̃ of p; zero the entry for q (the leak fix).
          p_new ← α · M.T @ p̃ + (1 − α) · p₀,    α = 0.85
          Re-normalize p_new to sum to 1 (handles dangling rows).
          If ‖p_new − p‖₁ < 10⁻⁶, stop.
          p ← p_new
  6.  Read off the leaf-block of the converged p; this gives one score
      per leaf.
  7.  Return the top-K leaves by score.
```

There is one row of code in there that is doing real work — step 5's
masked propagation. The rest is bookkeeping.

---

## 3. Results

All numbers below are over the full split: 954 queries (corpus rulings
that have ≥3 outgoing precedent citations *and* a parsable 8-digit
`tariffs[0]`) ranked against the 2,493-leaf candidate set.

### 3.1 The headline

| retriever | R@1 | R@10 | R@100 | MRR | p vs `bm25_notes` |
| :-- | --: | --: | --: | --: | --: |
| `bm25_leaf` (description only) | 0.051 | 0.113 | 0.296 | 0.075 | 5.3 × 10⁻²⁴ |
| **`bm25_notes`** (desc + breadcrumbs) | 0.075 | 0.248 | 0.582 | 0.130 | — (baseline) |
| `dense_leaf` (BGE-M3, desc only) | 0.032 | 0.095 | 0.257 | 0.052 | 7.3 × 10⁻²³ |
| `dense_notes` (BGE-M3, desc + breadcrumbs) | 0.050 | 0.160 | 0.555 | 0.093 | 4.8 × 10⁻⁹ |
| **`hpn_ppr`** (proposed) | **0.274** | **0.666** | **0.913** | **0.408** | **1.85 × 10⁻⁶⁷** |
| `hpn_ppr_leaky` (ablation) | 0.287 | 0.689 | 0.931 | 0.422 | 2.78 × 10⁻⁷³ |

The HPN retriever's R@10/H8 is **0.666**, a +41.8-percentage-point absolute
improvement over the strongest text baseline (BM25 over leaf descriptions
augmented with breadcrumb context, R@10 = 0.248) — a +168% relative lift.
Paired Wilcoxon test on per-query reciprocal rank gives p = 1.85 × 10⁻⁶⁷.
Top-100 reaches 0.913: for 91% of queries, the gold leaf is in the
top-100-leaf shortlist that HPN returns.

The dense baseline underperforms BM25 on this task, mirroring the
parallel-track ruling-retrieval finding. We argue in the paper that this
reflects a domain mismatch in the off-the-shelf encoder (HTSUS leaf
strings are not in BGE-M3's training distribution at sufficient density)
rather than a fundamental issue with dense methods. Domain-adapted dense
is a Tier-3 future-work item.

### 3.2 Per-level decomposition

| retriever | R@10 / H4 | R@10 / H6 | R@10 / H8 |
| :-- | --: | --: | --: |
| `bm25_notes` | 0.393 | 0.310 | 0.248 |
| **`hpn_ppr`** | **0.875** | **0.782** | **0.666** |
| **lift (pp)** | +48.2 | +47.2 | +41.8 |

Two things to read out of this table.

First, the H4 result for the BM25 baseline is 0.393. That means BM25 over
leaf+breadcrumb text, given a top-10 budget, fails to return *any leaf
under the right chapter* for over 60% of queries. The vocabulary mismatch
is severe enough that even chapter-level routing is unreliable from
text alone.

Second, the HPN lift is roughly uniform across H4, H6, H8 in absolute pp.
We had originally hypothesized — based on a "lexical solves H4, graph solves
H8" reading — that the H6 lift would be largest. The data does not support
that decomposition. Graph augmentation helps everywhere, and helps slightly
*more* at coarser levels, because BM25 itself is failing at coarse levels
(not just at fine ones).

### 3.3 Leak audit

The masked variant (the headline) scores R@10/H8 = 0.666. The leaky
variant — same algorithm without the query-row mask — scores 0.689. The
gap of 2.3 percentage points is real (paired Wilcoxon p < 10⁻⁵ on
per-query reciprocal rank), but small. We attribute the small magnitude
to the structure of the leak path: the only direct edge from a query to
its gold leaf is the single classification edge, and longer paths through
other rulings are legitimate inductive bias rather than label leakage.

The masked variant is what we report as the headline; the leaky number is
included only as the ablation that justifies the mask.

### 3.4 Era stratification

| query era | n | `bm25_notes` R@10 | `hpn_ppr` R@10 | lift (pp) |
| :-- | --: | --: | --: | --: |
| 1990–1999 | 498 | 0.273 | **0.737** | +46.4 |
| 2000–2009 | 181 | 0.238 | **0.652** | +41.4 |
| 2010–2019 | 190 | 0.211 | **0.568** | +35.7 |
| 2020+     |  83 | 0.217 | **0.506** | +28.9 |

Monotone with era: HPN's lift is largest on legacy 1990s queries, smallest
on 2020+ queries. The pattern is intuitive — the citation graph is denser
for older rulings (they have had more time to accumulate citers and to be
cited), so PPR has more signal to propagate. Modern NY rulings are still
accumulating their precedent network. HPN wins every decade, including
2020+ (where it more than doubles the BM25 baseline), but the absolute
margin shrinks for newer queries.

This pattern exactly matches what `parallel-track/REPORT.md` §11 found
for ruling-retrieval: graph augmentation helps where the graph is densely
populated. It is reassuring that the same principle holds in the
HTSUS-leaf retrieval setting — the corpus's structural property carries
across the two reformulations.

### 3.5 Chapter stratification (selected)

| chapter | n | `bm25_notes` R@10 | `hpn_ppr` R@10 | lift |
| :-- | --: | --: | --: | --: |
| 62 (woven apparel) | 127 | 0.260 | 0.835 | +57.5 |
| 85 (electrical machinery) |  95 | 0.421 | 0.495 |  +7.4 |
| 84 (machinery & mech. appl.) |  86 | 0.116 | 0.616 | +50.0 |
| 94 (furniture, toys, lighting) |  54 | 0.074 | 0.870 | **+79.6** |

The lift is largest where the lexical baseline is weakest — chapters with
generic product vocabulary (toys, furniture, textiles) where the
vocabulary mismatch between query and leaf description is most severe.
Chapter 85 (electrical machinery) has the smallest lift because its
product descriptions are technical and distinctive enough that BM25
already discriminates between leaves reasonably well (R@10 = 0.421, the
strongest of any chapter). HPN still wins chapter 85, but the margin is
narrow.

The chapter pattern complements the era pattern in a satisfying way: HPN
helps most exactly where text retrieval is weakest, both temporally
(legacy rulings with rich precedent and thin descriptions) and
domain-wise (textile/consumer-goods chapters with overlapping
vocabulary). The graph compensates for the lexical channel's failure
modes.

---

## 4. Summary

We reformulated HTSUS code prediction as retrieval over a heterogeneous
graph that combines the existing CBP precedent network with HTSUS taxonomy
nodes as first-class graph entities. The retriever is masked Personalized
PageRank with a leaf-block restriction at the end. The algorithm has one
hyperparameter (the standard α=0.85), no learned parameters, and runs in
6 ms per query on CPU.

The choice of PPR over alternatives — local graph methods, GNNs, node
embeddings — is driven by two requirements that emerged from the problem
structure: per-query personalization (different queries induce different
priors over seed rulings), and no training (the gold edges are exactly the
edges we want to predict, making clean train/test partitioning hard). PPR
is the simplest method that satisfies both.

Empirically, HPN improves Recall@10 at the H8 level from 0.248 (the
strongest text baseline) to 0.666 — a 41.8-percentage-point absolute lift,
significant at p < 10⁻⁶⁶ paired-Wilcoxon. The lift is consistent across
hierarchical levels (H4/H6/H8), across decades, and across HTSUS chapters.
It is largest where text retrieval is weakest, which is the pattern one
would predict if the graph is genuinely compensating for the lexical
channel's failures rather than just adding correlated signal.

The reformulation generalizes. Any corpus with (a) a typed precedent or
citation graph and (b) a hierarchical taxonomy with prior-instance labels
admits the same construction: medical concept supersession (UMLS),
diagnosis code retrieval (ICD versioning), regulatory text retrieval
(CFR amendments). We discuss these analogues in the paper's §7. The
unique contribution of this work is empirical — demonstrating that graph
signal is the dominant channel for HTSUS retrieval, that the precedent
network already encodes it, and that a lightweight, training-free method
suffices to exploit it.
