# cbp-cross

Pipeline for CBP CROSS rulings (rulings.cbp.gov):

1. **Scrape** all matching classification rulings from CROSS into a typed citation graph
2. **Expand** each cited authority's full text from the right upstream (CBP CROSS, USITC HTS, eCFR/GovInfo/Cornell, etc.) using Gemma-driven citation identification
3. **Extract** `(product, heading, reasoning, citations)` tuples per ruling — multiple per ruling when a ruling covers multiple products

Designed to feed a downstream LLM that takes a target ruling + its supporting authorities and reasons about classification.

## Pipeline

```
stage_a       → fetch all CROSS rulings matching the search query (~6,820)
build_graph   → typed CBP-to-CBP edges + degree-1 expansion + incomplete_citation_network flag
stage_b       → Gemma extracts every citation; fetch each citation's source; bundle per ruling [SAMPLED 250, seed=k]
stage_c       → Gemma extracts (product, heading, reasoning, citations) tuples per ruling [SAME 250, same seed]
```

Stages B and C operate on the SAME 250-case seeded sample (rulings with `incomplete_citation_network=False`). Use the same `--seed` for both so they line up.

## Setup

```sh
uv sync     # or:  pip install -e .
```

You'll also need a local **vLLM** server running Gemma:

```sh
# example — adjust model and port to your setup
vllm serve google/gemma-3n-E4B-it --port 8000
```

Configure via env vars or CLI flags:

```sh
export GEMMA_BASE_URL=http://localhost:8000/v1
export GEMMA_MODEL=google/gemma-3n-E4B-it
```

## Run

```sh
make stage-a              # ~10-15 min for all 6,820
make build-graph          # ~15-30 min depending on citation expansion
make stage-b SEED=42      # 250 rulings, seeded sample; Gemma + multi-source fetch
make stage-c SEED=42      # SAME 250 rulings; tuple extraction
make report
```

All stages are resumable (skip-if-exists). Pass `--force` to reprocess.

## Storage

```
data/
├── listing.jsonl              # search-results audit trail
├── rulings/{N}.json           # full ruling JSON per file (Stage A + build_graph)
├── errors/{N}.raw             # raw bodies of unparseable responses
├── bundles/{N}/               # Stage B output
│   ├── citations.json         # Gemma-extracted citation list
│   ├── references/*.md        # one verbatim source per cited authority
│   ├── entry.json             # ruling metadata + counts + provenance
│   └── MANIFEST.md            # human-readable summary
├── tuples/{N}.json            # Stage C output: (product, heading, reasoning, citations) tuples
├── gri_cache/                 # cached GRI PDF + extracted text
├── index.sqlite               # rulings + ruling_citations + bundles + tuples
└── scrape.log                 # JSONL audit log
```

## SQLite schema

See [`lib/schema.sql`](lib/schema.sql). Four tables:

- **`rulings`** — one row per fetched (or attempted) ruling
- **`ruling_citations`** — typed CBP-to-CBP edges (`references` / `revokes` / `modifies` / `revoked_by` / `modified_by`)
- **`bundles`** — Stage B status per ruling (citation_count, references_resolved, references_missing, status, seed)
- **`tuples`** — Stage C output, one row per (product, heading, reasoning, citations) tuple

## Gemma prompts

- **Stage B** asks Gemma to identify every citation in the body text and emit a structured list with `{type, raw_string, normalized_id, notes}`. Vlm-side guided JSON enforces the schema. The dispatcher then routes each typed citation to its source-specific fetcher.
- **Stage C** asks Gemma to extract one tuple per distinct product, with `heading` constrained to the authoritative `tariffs[]` array from ruling metadata.

Both prompts use `response_format={"type": "json_object"}` and pass a vLLM-extra `guided_json` schema for strict structured output.

## Citation source coverage (Stage B)

| Citation type | Source | Status |
|---|---|---|
| `prior_ruling` | local `data/rulings/` → CROSS API fallback | full text |
| `hts` / `hts_chapter` | USITC reststop API per chapter | JSON |
| `usc` | Cornell LII | HTML |
| `cfr` | eCFR API (≥2017) → GovInfo bulk XML → Cornell LII | XML/HTML, with closest-edition fallback |
| `gri` | USITC PDF, cached, extracted via pdftotext | text |
| `treasury_decision` | stub (manual lookup required) | missing |
| `explanatory_note` | stub (WCO, paid) | missing |
| `court_case` | stub (CourtListener API would need auth) | missing |
| `other` | stub | missing |

Stubs always write a `.md` with `fetch_status: missing` and a `note` explaining why — never silent drops.

## Reproducibility

- `--seed` controls the 250-case sample for stage_b / stage_c. Use the SAME seed for both so they operate on the same set.
- The sample only includes rulings with `incomplete_citation_network=False` (i.e. all degree-1 cited CBP rulings successfully resolved during build_graph).

## Politeness

- 5-10 concurrent CBP requests, 50-150ms random jitter
- Custom User-Agent: `adalat-ai-research/0.1 (sai@adalat.ai)`
- 30s read timeout
- Tenacity exponential backoff on 429/5xx/timeout

## Adopted patterns

The Stage B source-fetcher tier-fallbacks (HTSUS / CFR / USC / GRI) are adapted from `~/Downloads/data/scraper/fetch.py` — same URL patterns, same YAML-front-matter `.md` output, same "stub-everything-missing" discipline.
