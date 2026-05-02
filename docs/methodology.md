# Methodology: CBP CROSS Classification Pipeline and Evaluation

## 1. Data Source

All rulings are sourced from the **U.S. Customs and Border Protection (CBP) CROSS system** (rulings.cbp.gov), a publicly accessible database of binding tariff classification rulings issued under 19 U.S.C. § 1625. Each ruling constitutes an authoritative legal determination of the correct Harmonized Tariff Schedule of the United States (HTSUS) classification for a described product, issued by CBP's Office of Regulations and Rulings or a port director.

The corpus covers rulings from 1989 to present across all commodity categories. The initial retrieval query filters for classification rulings referencing the General Rules of Interpretation (GRI), yielding **6,820 rulings** in the default search scope.

---

## 2. Pipeline Overview

The pipeline proceeds in four sequential stages, each producing artifacts consumed by the next.

```
Stage A  →  Stage B  →  Stage C
(scrape)    (bundle)    (extract tuples)
               ↑
          build_graph
          (citation graph)
```

### Stage A — Ruling Discovery and Fetch

The CROSS search API is queried to retrieve ruling metadata (ruling number, date, subject, HTS classifications, related rulings). For each ruling, the full text is fetched from the CROSS detail endpoint and stored as a JSON file under `data/rulings/{N}.json`. The metadata includes a `tariffs` array containing the authoritative HTSUS subheadings assigned by CBP.

**Yield:** 6,820 ruling JSON files; ruling metadata indexed in SQLite.

### Citation Graph Construction

A typed citation graph is built from the structured `relatedRulings`, `revokes`, `modifies`, `revokedBy`, and `modifiedBy` arrays present in each ruling's API response. No LLM is used at this stage — the graph edges are read directly from CBP-provided metadata. A degree-1 expansion fetches all cited rulings not already in the corpus (e.g., predecessor rulings cited in revocations). Each Stage-A ruling is flagged `incomplete_citation_network = 1` if any cited ruling could not be resolved, and `0` if the full network is available locally.

**Yield:** typed ruling-to-ruling citation edges; `incomplete_citation_network` flag per ruling.

### Stage B — Citation Extraction and Reference Bundling

A deterministic seeded sample of **250 rulings** is drawn from Stage-A rulings with `incomplete_citation_network = 0` (complete citation networks). For each sampled ruling, a local Gemma model (`google/gemma-4-26B-A4B-it`, served via vLLM at `max_model_len = 30,000`) is prompted to extract every citation to a legal authority from the ruling body text. Citation types include:

| Type | Examples | Fetch source |
|---|---|---|
| `hts` | `8537.10.90`, `6110.20.2075` | USITC HTS API (per 4-digit heading) |
| `hts_chapter` | chapter 39, chapter 84 | USITC HTS API (per chapter) |
| `gri` | GRI 1, GRI 3(b) | USITC PDF, cached |
| `cfr` | 19 C.F.R. § 177.9 | eCFR API → GovInfo → Cornell LII |
| `usc` | 19 U.S.C. § 1625 | Cornell LII |
| `prior_ruling` | HQ H336180, NY N094918 | Local cache → CROSS API |
| `court_case` | *Rollerblade v. United States* | stub (CourtListener requires auth) |
| `explanatory_note` | EN(VIII) to GRI 3(b) | stub (WCO, not freely available) |
| `treasury_decision` | T.D. 89-80 | stub |

For each citation, the verbatim source text is fetched and written as a YAML-front-matter Markdown file under `data/bundles/{N}/references/`. A `MANIFEST.md` records fetch status per citation; citations that cannot be fetched are recorded as `fetch_status: missing` (never silently dropped).

**Yield:** per-ruling bundle directory containing `citations.json`, `references/*.md`, `entry.json`, and `MANIFEST.md`; `bundles` table rows in SQLite.

#### HTS Reference Granularity

HTS references are fetched at the **4-digit heading level** using the USITC REST API (`from={NNNN}&to={NNNN+1}`), returning only the subheadings under that parent heading with fields limited to `htsno`, `indent`, `description`, `superior`, and `units`. This yields files averaging 3–15 KB versus 300–500 KB for full chapter files, improving LLM context efficiency without information loss.

### Stage C — Tuple Extraction

For the same 250-case sample (identical seed), Gemma extracts one structured tuple per distinct classified product from each ruling. The tuple schema is:

```
{product, heading, reasoning, citations}
```

- `heading` is constrained to appear **verbatim** in the ruling's `tariffs` metadata array (the authoritative CBP-provided ground truth).
- `reasoning` is a 3–6 sentence plain-English explanation of the controlling GRI, key notes, essential-character analysis, and precedent.
- `citations` lists authority labels exactly as they appear in the ruling text.

**Yield:** `data/tuples/{N}.json` per ruling; `tuples` table rows in SQLite.

---

## 3. Dataset Statistics

| Metric | Value |
|---|---|
| Total rulings fetched (Stage A) | 6,820 |
| Rulings with complete citation network | ~5,400 |
| Sampled for Stage B/C (seed = 42) | 250 |
| Stage B bundles completed (`ok`) | 221 |
| Stage B bundles with zero missing refs | 194 |
| Stage C tuples extracted | ~267 |
| Tuples with complete bundles (eval-eligible) | ~190 |
| Eval subset (rulings dated ≥ 2005) | 102 tuples / 87 rulings |

Citation type distribution across 194 complete bundles:

| Type | Count |
|---|---|
| `gri` | 322 |
| `hts` | 302 |
| `cfr` | 176 |
| `prior_ruling` | 41 |
| `hts_chapter` | 16 |
| `usc` | 4 |

Input token distribution (ruling text + all references, ~4 chars/token):

| Percentile | Tokens |
|---|---|
| p25 | 26,120 |
| p50 (median) | 31,903 |
| p75 | 35,346 |
| p90 | 49,320 |
| p95 | 71,519 |

---

## 4. Evaluation Protocol

### Task Definition

Given a **product description** and the **verbatim text of all supporting reference materials** fetched in Stage B (HTSUS schedule excerpts, GRI rules, CFR regulations, and prior CBP rulings), a model is asked to predict the correct HTSUS subheading and provide a one-sentence classification rationale. No ground-truth headings or candidate lists are provided to the model.

### Eval Subset Selection

Rulings are included in evaluation only if:
1. A Stage C tuple exists (classification ground truth is available).
2. The Stage B bundle has **zero missing references** (no `| missing |` in `MANIFEST.md`) — ensuring the model receives complete supporting material.
3. The ruling is dated **2005 or later** — excluding pre-2005 rulings whose HTSUSA subheading codes have been restructured in the current HTS schedule, making exact-match comparison against current fetched references invalid.

### Accuracy Metrics

HTSUS codes are structured as 10-digit codes (`NNNN.NN.NNNN`) where:
- **Digits 1–4**: Heading (internationally harmonized, determinative of legal category)
- **Digits 5–6**: International HS subheading (duty-structure level)
- **Digits 7–8**: U.S. subheading (determinative of duty rate)
- **Digits 9–10**: Statistical suffix (Census annotation, does not affect duty)

Four match tiers are reported, comparing stripped-dot digit strings:

| Metric | Digits compared | Significance |
|---|---|---|
| Exact match | All 10 | Full subheading including statistical suffix |
| 8-digit match | First 8 | U.S. duty-rate subheading (primary legal threshold) |
| 6-digit match | First 6 | International HS subheading |
| 4-digit match | First 4 | Heading identification |

The **8-digit match** is the primary evaluation metric, as it corresponds to the U.S. tariff rate subheading — the level at which duty liability is determined. The near-zero exact-match rate across models reflects a data quality artifact: the CBP API frequently returns truncated 6- or 8-digit codes in its `tariffs` metadata, making 10-digit exact match structurally unachievable even with correct classification.

### Results

| Model | Tuples | Exact | 8-digit | 6-digit | 4-digit | Errors | Mean input tokens |
|---|---|---|---|---|---|---|---|
| `openai/gpt-5.4-mini` | 102 | 1.0% | **40.2%** | 51.0% | 82.4% | 0% | 37,535 |
| `deepseek/deepseek-v4-flash` | 82\* | 1.2% | **39.0%** | 46.3% | 90.2% | 18% | 33,409 |

\* 18 errors for DeepSeek due to rate limiting (429) and unsupported `json_schema` response format.

### Interpretation

Both models achieve similar 8-digit accuracy (~40%), indicating the task difficulty is largely inherent rather than model-specific at this scale. The large gap between 4-digit (82–90%) and 6-digit (46–51%) accuracy identifies the **heading-to-subheading discrimination** as the binding constraint: models reliably identify the correct legal category (heading) but struggle to navigate the U.S.-specific subheading branching criteria without more targeted guidance on subheading-level distinctions.

The 6-digit → 8-digit gap is smaller (~10 pp), suggesting that once the correct international subheading branch is identified, U.S. refinement is relatively straightforward from the reference material.

---

## 5. Known Limitations

- **Stub citations**: Court cases, WCO Explanatory Notes, and Treasury Decisions are recorded but not fetched (no free authoritative upstream). Bundles containing only these stub types are excluded from evaluation but remain in the dataset.
- **CBP metadata truncation**: The `tariffs` array in CROSS API responses sometimes contains 6- or 8-digit codes rather than the full 10-digit statistical subheading. Ground truth quality is bounded by CBP's own data.
- **Historical HTSUS restructuring**: Pre-2005 rulings use HTSUSA subheading codes that may no longer exist in the current HTS schedule, rendering evaluation against current reference material invalid. The `--min-year` filter mitigates this.
- **Single seed**: Results reported for seed = 42 (250-ruling sample). Variance across seeds has not been measured.
- **Extraction model**: Stage B/C use `google/gemma-4-26B-A4B-it` locally. Citation extraction quality is a ceiling on bundle completeness and tuple accuracy.
