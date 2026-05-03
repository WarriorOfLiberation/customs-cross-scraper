# parallel-track-HPN — TODO

Pending work toward an EMNLP-defensible result. Tier-1 (T1.1–T1.6) is shipped;
see `REPORT.md`. Items below are listed in priority order.

---

## Tier-2 (high-value novelty extensions, ~1 week)

### T2.1 — Hybrid scoring: HPN + dense

**Why.** The headline HPN-PPR R@10 / H8 = 0.666 was achieved without using the
dense channel. Linear-combine HPN-PPR scores with normalized dense scores; tune
α on a held-out 100-query split; report best. Likely +2-5pp over HPN alone, and
defends against the "dense + graph" reviewer ablation.

**How.**
1. Add `leaf_retrievers/hybrid.py` — interpolation of any two `LeafRetriever`s
   on z-scored scores (mirror parallel-track/`retrievers/`'s α-combine pattern).
2. Add a held-out split: split queries 80/20 in `data.py:HPNData` (or a new
   `_dev_split` field); tune α on the dev 20% by R@10 / H8.
3. Run on full set with the tuned α; add row to `outputs/tables/leaderboard.csv`.
4. Update `compare.py` to plot the hybrid alongside HPN.

**Smoke.** `uv run python parallel-track-HPN/run.py --retriever hpn_ppr+dense_notes --limit 50`

**Effort.** Half-day.

### T2.2 — Cross-classifier comparison (the punchline)

**Why.** Demonstrates HPN is robust to frontier-LLM saturation. Compare three
classifiers on the existing 102-tuple eval (`eval/run.py`):
1. Pure HPN: top-1 H8 prediction (no LLM in the loop)
2. Pure LLM: zero-shot with no retrieval
3. HPN-constrained LLM: prompt the LLM with HPN's top-K leaves as candidates,
   use guided-decoding to constrain the output to one of them.

The third should beat both (1) and (2) at H8 accuracy, demonstrating retrieval
+ constrained generation > pure generation. This is the *frontier-models-don't-
dissolve-this* punchline, paper §6.

**How.**
1. `parallel-track-HPN/cross_classifier.py` — orchestrator over the 3 classifiers.
2. Reuse `eval/run.py:LLMClient` and the existing prompt machinery.
3. For HPN-constrained: send top-10 HPN candidate leaves + their descriptions
   as context, instruct the model to choose one. Use the OpenAI-compat
   `guided_choice` or similar grammar-constrained decoding if available.
4. Stratify by per-tuple HPN top-1 correctness: when HPN top-1 is correct,
   does the LLM follow it? when wrong, does the LLM override?

**Smoke.** `uv run python parallel-track-HPN/cross_classifier.py --model gpt-5.4-mini --limit 20`

**Effort.** 2-3 days. Most expensive item by far ($30-50 in API calls for the
~10 model × 102-tuple matrix).

### T2.3 — Stale-precedent dataset finding (formerly N2)

**Why.** A one-paragraph §3 finding for the paper. Quantifies the X% of
citations to revoked rulings (cf. `analysis/REPORT.md` Q8 in the wider repo).
Not a method contribution in v5; just establishes a dataset feature.

**How.**
1. `parallel-track-HPN/analysis/stale_audit.py` — for each `(R', revokes, R)`
   pair, count corpus rulings citing R that don't also cite R'.
2. Aggregate: % of `references` edges in the corpus that point to a
   subsequently-revoked ruling without redirect.
3. One paragraph in `REPORT.md` §6 (Motivation).

**Effort.** ~3 hours.

---

## Tier-3 (drop freely if pinched)

### Domain-adapted dense (LegalBERT or continued pretraining)

Off-the-shelf BGE-M3 underperforms BM25 on this corpus (parallel-track finding,
mirrored here). A domain-adapted dense — LegalBERT, or a continued-pretrained
BGE-M3 on CBP rulings — would likely lift the dense baseline. Compute budget
($200 cap) makes this a stretch goal.

Likely outcome: dense lifts to BM25-notes parity, HPN still wins by ~30pp.
Confirms HPN gain is orthogonal to text encoder quality.

**Effort.** 2-3 days for LegalBERT swap; 1 week for continued pretraining.

### Heterogeneous retrieval extended to GRI / CFR / USC nodes

Extend the graph with GRI rules, CFR sections, USC sections as additional node
types — making the retriever return any kind of authority, not just HTSUS
leaves. Interesting but blows scope for a focused submission.

**Effort.** 1-2 weeks. Out of scope for current submission; future-work
section in the paper.

### LLM-as-judge baseline

Reviewer-anticipating defense. Use a frontier LLM (zero-shot) to judge the
top-K HPN candidates against the query and pick one. Compare to HPN-constrained
LLM (which uses guided decoding to commit to one candidate).

**Effort.** ~1 day. Best deferred until T2.2 ships.

### Citation-grounded reasoning faithfulness (formerly N3)

Originally proposed in v4. Drop until everything else lands. The bar for
EMNLP main is met by HPN alone; this would be a separate paper.

### Bibliographic-coupling rerank as additional baseline

Mirror parallel-track's bibliographic-coupling alongside HPN-PPR for
completeness. Small lift expected (~2-5pp). Easy add (~3 hours).

### LLM-as-judge for retrieval evaluation

Have an LLM rate top-K HPN candidates as relevant/not-relevant; compute
NDCG@K with LLM-judged relevance. This addresses the "your gold is just
tariffs[0], might be wrong" worry. Cost: ~$30 for 1000 queries × 10
candidates.

**Effort.** ~1 day.

### Multi-seed BGE-M3 leaf encoding sensitivity

Run the dense leaf encoding under 3 different seeds; report variance. Quick
defense against "your dense numbers are noise". Probably moot since dense
underperforms BM25, but reviewer-friendly.

**Effort.** ~3 hours.

---

## Pointers

- Tier-1 reproducibility: `parallel-track-HPN/REPORT.md` §8
- Underlying ruling-retrieval results: `parallel-track/REPORT.md`
- Wider corpus analyses: `analysis/REPORT.md` (12 questions, 8 publishable findings)
- Existing classification eval harness: `eval/run.py` (used by T2.2)
