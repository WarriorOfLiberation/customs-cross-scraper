# parallel-track — TODO

Pending work toward an EMNLP-defensible result. Each item is self-contained
enough to pick up and execute. Items are listed in priority order.

---

## 1. Era-stratified leaderboard

**Why.** The 50-query smoke showed graph augmentation specifically rescuing
doctrinal queries; the 1,000-query full benchmark showed it doesn't. The
difference is that the smoke (alphabetically first 50 ruling numbers) is
dominated by legacy 1980s-90s HQ rulings. Stratifying R@K by issuance decade
should turn that observation into a finding: graph augmentation likely helps
more on legacy-era queries (where the citation graph is densest) than on
modern NY-era queries (where the graph is sparser).

If this hypothesis holds, the paper's narrative becomes
*"graph augmentation helps where the graph is densely populated, and we
characterize the density gradient by ruling era and HTS chapter."* That's a
real empirical finding, not a methods-paper artifact.

**How.**

1. Add a `decade` field to the per-query output of `eval.QueryResult`. Already
   available in `Split.metadata[qid]['year']` — just route it through.
2. Extend `eval.stratified_report` to take a custom strata-mapper:
   ```python
   def stratified_report(results, strata_map: Callable[[str], str], ...) -> dict:
       """strata_map: qid -> stratum label (e.g. '1989-1999')."""
   ```
3. In `run.py`, after the existing doctrinal/vanilla report, also build an
   era report using a decade-bucket mapper.
4. In `compare.py`, add a per-era CSV table and a 5-panel Recall@K plot
   (one panel per decade bucket: 1989-1999, 2000-2009, 2010-2019, 2020+,
   plus an `all` panel for reference).
5. Save:
   - `outputs/tables/era_leaderboard.csv`
   - `outputs/figures/recall_at_k_by_era.pdf`

**Decade query counts to expect** (from `analysis/REPORT.md` Q7):

| decade | rulings issued |
|---|---|
| 1989-1999 | 4,743 (most) |
| 2000-2009 | 2,496 |
| 2010-2019 | 1,793 |
| 2020+ | 684 |

**Hypothesis to test.** R@10 lift over BM25 is ranked:
1989-1999 > 2000-2009 > 2010-2019 ≈ 2020+. If the gradient is monotone,
publish it. If 2020+ has a *lower* lift than 2010-2019, the story is
"recent NY rulings have less graph signal" — also publishable.

**Estimated effort.** 1–2 hours to wire and re-run all four retrievers (the
runs themselves cost ~18s each). Ablation results write into the existing
output structure.

---

## 5. Dense retrieval baseline

**Why.** BM25 is the canonical text-retrieval baseline, but dense retrievers
(sentence-transformers + FAISS) typically beat BM25 by 4–10 R@K absolute on
modern IR benchmarks. The first reviewer question on any retrieval paper in
2025 is *"why didn't you compare to dense?"* The bm25s swap made the rest of
the experiment fast enough that adding a dense baseline is no longer a
budget concern.

We need this to make any methods claim defensible. Without it, the comparison
is "graph beats text" only when text means BM25 — a reviewer can argue we'd
get the same lift from going dense and skipping the graph.

**How.**

1. Pick a model. Default options, in order of reviewer-recognition:
   - `intfloat/e5-large-v2` — strong general-purpose, 1024-dim, ~24 GB FP32
     index for 9.3K docs (well under our memory budget)
   - `BAAI/bge-large-en-v1.5` — strong, 1024-dim
   - `sentence-transformers/all-mpnet-base-v2` — smaller (768-dim), faster
2. Add `parallel-track/retrievers/dense.py`:
   - `class DenseRetriever(Retriever)` with `name = 'dense_e5'` (or chosen model)
   - `__init__` takes model name, embedding dim
   - `index(split)`: load model, encode `corpus_text` into a FAISS
     `IndexFlatIP` (or `IndexHNSWFlat` for speed); cache embeddings to
     `parallel-track/.cache/dense_{model_slug}.npz` so re-runs skip encoding
   - `score_all(query_text)`: encode query, return cosine-similarity scores
     in corpus order — same contract as BM25Retriever
3. Add hybrid `dense + cocite` and `dense + ppr` retrievers (parallel
   structure to bm25 hybrids), to test whether graph signal is additive over
   dense or only over BM25.
4. Update `run.py:all_retrievers` to register the new options.
5. Add to `pyproject.toml [analysis]`:
   - `sentence-transformers>=2.7`
   - `faiss-cpu>=1.7` (use `faiss-gpu` if a GPU is available; CPU is fine for 9.3K docs)

**Resource cost.**

- Encoding 9.3K corpus docs (mean 6K chars truncated to 512 tokens) on CPU:
  ~5–10 minutes one-time, cached. On a GPU: <1 minute.
- Per-query inference: ~10ms on CPU, <1ms on GPU.
- Disk: ~36 MB embeddings cache (9300 × 1024 dim × 4 bytes).

**Expected outcome.**

- Dense beats BM25 by 4–10 R@10 absolute (consistent with public benchmarks).
- `dense + cocite` and `dense + ppr` add another 5–10 R@10 absolute on top.
- Net: graph augmentation contribution holds, but the absolute baseline shifts
  up.

If `dense + ppr ≈ bm25 + ppr` numerically, that's a finding too: graph signal
saturates the retrieval ceiling regardless of text backbone.

**Estimated effort.** Half-day. ~80% of the time is verifying numerical
stability (cosine vs L2, FP16 vs FP32), running the encode pass once, and
tuning `α` for the hybrid. Once shipped, ablations are free (re-runs are <1
minute).

---

## Pointers

- Existing retriever pattern to copy: [`parallel-track/retrievers/bm25.py`](retrievers/bm25.py) and [`parallel-track/retrievers/ppr_rerank.py`](retrievers/ppr_rerank.py)
- Per-query metric pipeline: [`parallel-track/eval.py`](eval.py) — `aggregate` and `stratified_report` are the extension points
- Per-retriever output convention: [`parallel-track/run.py`](run.py:148) writes `{name}{scope_suffix}.{jsonl,summary.json}`
- The leaderboard plot is in [`parallel-track/compare.py`](compare.py); add per-era panels there
- For the speed and gold-scope context, see [`parallel-track/REPORT.md`](REPORT.md) §1, §3, §11
