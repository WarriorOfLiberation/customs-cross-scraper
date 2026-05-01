# cbp-cross — AI-collaborator context

This file is loaded automatically when Claude Code opens this project. Read it first before
making changes. **For user-facing setup/run docs see [README.md](README.md).**

## What this project is

A 4-stage pipeline that turns CBP CROSS rulings (rulings.cbp.gov) into LLM-ready bundles:

```
stage_a       → fetch all CROSS rulings matching a search query (~6,820 in default scope)
build_graph   → typed CBP-to-CBP citation graph + degree-1 expansion + incomplete_flag
stage_b       → Gemma extracts every citation; fetch each citation's source verbatim;
                bundle per ruling [SAMPLED 250, seed=k]
stage_c       → Gemma extracts (product, heading, reasoning, citations) tuples per ruling
                [SAME 250, same seed]
```

Downstream consumer is a customs-classification copilot at Adalat.ai that takes a target ruling
+ all its supporting authorities and reasons about classification.

## Run order and the seed contract

1. `make stage-a` — fills `data/rulings/{N}.json` + populates `rulings` table
2. `make build-graph` — fills `ruling_citations` edges, fetches cited CBP rulings (degree-1),
   sets `incomplete_citation_network` flag per Stage-A ruling
3. `make stage-b SEED=k` — samples 250 rulings with `flag=False`, deterministically
4. `make stage-c SEED=k` — **MUST use the same seed as stage-b** to operate on the same 250

Stages B and C share `sample_rulings()` (defined in [stage_b.py](stage_b.py), imported by
[stage_c.py](stage_c.py)) so identical seed → identical sample.

## Where to look for what

| Concern | File |
|---|---|
| HTTP client (httpx async, retry, jitter, IIS cookie bootstrap) | [lib/http_client.py](lib/http_client.py) |
| Atomic JSON writes, SQLite init, log appender | [lib/storage.py](lib/storage.py) |
| Per-source fetchers (HTSUS / USC / CFR / CROSS / GRI / stubs) | [lib/sources.py](lib/sources.py) |
| Citation-id normalizer (Gemma output → canonical form) | [lib/normalize.py](lib/normalize.py) |
| vLLM OpenAI-compat client (Gemma) | [lib/gemma.py](lib/gemma.py) |
| Schema (rulings, ruling_citations, bundles, tuples) | [lib/schema.sql](lib/schema.sql) |
| Stage A search/discovery + per-ruling fetch loop | [stage_a.py](stage_a.py) |
| Graph build + degree-1 expansion + incomplete flag | [build_graph.py](build_graph.py) |
| Stage B prompt + dispatcher + bundle assembly | [stage_b.py](stage_b.py) |
| Stage C prompt + tuples extraction | [stage_c.py](stage_c.py) |
| Reporting / per-ruling drill-down | [report.py](report.py) |
| Gold-standard extraction examples (5 rulings) | [docs/gold-rulings.md](docs/gold-rulings.md) |
| Prompt design rationale | [docs/prompt-design.md](docs/prompt-design.md) |

## Key design decisions

1. **Don't filter, flag.** The user explicitly chose "flag with `incomplete_citation_network`,
   don't drop" — every Stage-A ruling stays in the dataset. Stage B/C sample only from
   complete-network rulings, but the dropped ones remain queryable.

2. **CBP-ruling graph is server-supplied; in-text citations are LLM-extracted.** The CROSS
   detail API gives us pre-structured `relatedRulings` / `revokes` / `modifies` / `revokedBy` /
   `modifiedBy` arrays — `build_graph.py` reads them directly, no LLM needed. Citations to
   non-CBP authorities (HTSUS / GRI / EN / court / statute / CFR) live only in body text;
   Stage B uses Gemma for those because regex was too brittle (see prompt-design.md).

3. **Normalize Gemma's output BEFORE dispatching.** Gemma produces near-correct but messy
   `normalized_id` values (`8537.10.20` instead of `8537_10_20`, `HQ 071823` instead of
   `071823`, footnote-bled `9540611` instead of `954061`). [lib/normalize.py](lib/normalize.py)
   rewrites them to canonical form per type so the dispatcher routes reliably.

4. **Few-shot examples in both prompts.** Initial prompts described the format abstractly; smoke
   tests showed the schema isn't enough — the model needs to SEE worked examples covering the
   real format variants in CBP rulings (HTSUSA legacy, footnote bleed, three EN format variants
   for the same note, "Section XV" ≠ Chapter 15, "Section 625" = 19 USC 1625, etc.).

5. **Bundle layout adopted from `~/Downloads/data/scraper/`.** Same `oracle_dataset/{N}/{
   citations.json, references/*.md, entry.json, MANIFEST.md}` structure, same YAML-front-matter
   `.md` format, same "stub everything missing, never silent drop" discipline. The fetcher tier
   fallbacks (CFR especially: eCFR API → GovInfo bulk XML probe → Cornell LII TOC walk) are
   adapted nearly verbatim from that scraper's `fetch.py`.

6. **Atomic writes everywhere.** Every JSON file is written to `{path}.tmp` then renamed —
   a Ctrl-C mid-write never produces a half-file masquerading as fetched. Resume = `if path.exists()`.

## Known gaps and unverified assumptions

- **vLLM model name**: Defaulted to `google/gemma-3n-E4B-it`. The user originally said
  "gemma-26b-a4b-it" which doesn't parse as a published Gemma model — could be a typo for
  `gemma-3n-E4B-it`. Confirm with the user the exact `vllm serve` invocation before running B/C
  for real. Both stages accept `--model` and `--base-url`, plus `GEMMA_MODEL` / `GEMMA_BASE_URL`
  env vars.

- **Gemma JSON schema enforcement**: We send `response_format: {"type": "json_object"}` (OpenAI
  compat) AND `guided_json: <schema>` (vLLM extra). vLLM honors `guided_json` via xgrammar /
  lm-format-enforcer; servers that don't will silently ignore it and fall back to the
  json_object hint. If schema enforcement is critical in production, verify the server is
  running with `--guided-decoding-backend xgrammar` (or equivalent) and pass `guided_json` works.

- **GRI PDF requires `pdftotext` (poppler)**. Without it `lib/sources.fetch_gri()` writes a
  missing-stub. Install: `brew install poppler`.

- **Court cases / Explanatory Notes / Treasury Decisions are STUBS** — every reference is
  recorded with `fetch_status: missing` and a note explaining why (no free upstream). Court
  cases COULD be fetched via CourtListener API but require auth — punted to a follow-up.

- **Footnote-bleed heuristic is best-effort.** [lib/normalize.py](lib/normalize.py) strips a
  trailing digit if a numeric ruling ID is exactly 7 digits. False positive risk: a real
  7-digit ruling (rare but possible in some legacy formats) would get wrongly truncated.
  Confirmed against H342925's known cases (`HQ 9540611` → `954061` works).

- **The `tariffs[]` metadata field IS the ground truth for Stage C.** Stage C constrains
  `heading` to verbatim entries from this field. If this metadata is wrong (CBP API bug), the
  tuples are wrong — but we have no better source.

- **Akamai politeness**: 50-150ms jitter + 10-worker cap + IIS session cookie bootstrap. We
  haven't been throttled in smoke testing (~50 requests). If a real run gets 429/503 streaks,
  drop concurrency to 5 and add a 1s base delay.

- **`relatedRulings` staleness**: Stage A and build_graph run minutes apart; if a ruling is
  modified by CBP between the two, the stored arrays may not match the live API. Acceptable
  for one-shot scrape; document if rerunning later.

## How to test changes (smoke testing pattern)

The pipeline depends on a real Gemma server for Stage B/C, but we can fully test plumbing
without one by **monkey-patching `gemma.GemmaClient.chat_json` to return canned data** and
running `await stage_b._amain(...)` directly. This validates: dispatcher routing, normalizer,
fetcher dispatch, bundle assembly, SQLite writes, atomic file writes.

Pattern (see git history for full examples that have been deleted from the repo):

```python
import asyncio
from lib import gemma

DIRTY = {"citations": [{"type": "hts", "raw_string": "8537.10.20", "normalized_id": "8537.10.20"}, ...]}

async def fake_chat_json(self, system, user, **kw): return DIRTY
async def fake_health(self): return True

gemma.GemmaClient.chat_json = fake_chat_json
gemma.GemmaClient.health = fake_health

import stage_b
stage_b.sample_rulings = lambda c, s, n: ["H336180"]
asyncio.run(stage_b._amain(seed=42, n=1, concurrency=1, base_url="x", model="x", force=True))
```

To validate just the normalizer:

```python
from lib.normalize import normalize_citation
print(normalize_citation({"type": "prior_ruling", "raw_string": "HQ 9540611", "normalized_id": "9540611"}))
# {'type': 'prior_ruling', 'raw_string': 'HQ 9540611', 'normalized_id': '954061'}
```

For real end-to-end, run `make stage-a -- --limit 5` for a tiny sample then build_graph.

## Pipeline I/O contracts

### Stage A
- Input: search query (default classification + GRI without EN), CROSS API
- Output: `data/listing.jsonl`, `data/rulings/{N}.json`, `rulings` rows with
  `source_stage='A'`, `http_status` (200/404), `subject`/`categories`/`tariffs_json`/etc.
- Resume: skip if `data/rulings/{N}.json` exists

### build_graph
- Input: `data/rulings/*.json`
- Output: `ruling_citations` rows (typed edges from `relatedRulings`/`revokes`/`modifies`/
  `revokedBy`/`modifiedBy`); newly-fetched `data/rulings/{N}.json` for cited rulings (with
  `source_stage='B'`); `incomplete_citation_network` flag set on Stage-A rulings
- Resume: idempotent — re-running upserts edges with `OR IGNORE`, re-resolves flags

### Stage B
- Input: `data/rulings/{N}.json` for the 250-case seeded sample (filter: `source_stage='A'
  AND http_status=200 AND incomplete_citation_network=0`)
- Per-ruling output:
  - `data/bundles/{N}/citations.json` — Gemma-extracted citation list (post-normalization)
  - `data/bundles/{N}/references/*.md` — one verbatim source per cited authority
  - `data/bundles/{N}/entry.json` — ruling metadata + counts + `pipeline.extraction_model`
  - `data/bundles/{N}/MANIFEST.md` — human-readable summary
  - `bundles` row with `status` ∈ {`ok`, `gemma_failed`, `partial`}
- Resume: skip if `bundles/{N}/entry.json` exists; `--force` reprocesses

### Stage C
- Input: same 250-case sample as Stage B (same seed). Reads
  `data/rulings/{N}.json` directly for body text, NOT `bundles/{N}/`.
- Per-ruling output:
  - `data/tuples/{N}.json` — array of (product, heading, reasoning, citations) tuples
  - one `tuples` row per tuple
- Resume: skip if `data/tuples/{N}.json` exists

## Citation source coverage (Stage B)

| Citation type | Source | Status | Notes |
|---|---|---|---|
| `prior_ruling` | local `data/rulings/` → CROSS API fallback | ✓ verbatim | local first via file:// URL |
| `hts` / `hts_chapter` | USITC reststop API per chapter | ✓ JSON | dotted codes collapsed to chapter file |
| `hts_section` | (none — CBP publishes section notes per chapter) | stub | recorded but not fetched |
| `usc` | Cornell LII | ✓ HTML | |
| `cfr` | eCFR API (≥2017) → GovInfo bulk XML → Cornell LII | ✓ XML/HTML | tier fallback with closest-edition note |
| `gri` | USITC PDF, cached, pdftotext | ✓ text | requires `pdftotext` |
| `treasury_decision` | (manual lookup) | stub | could implement Fed Reg search |
| `explanatory_note` | (WCO paid) | stub | not freely scrapable |
| `court_case` | (CourtListener requires auth) | stub | future enhancement |
| `other` | (varies) | stub | catch-all for chapter notes, public laws, etc. |

Stubs always write a `.md` with `fetch_status: missing` and a `note` explaining why. Never
silent drops.

## Pointers

- Plan file: `~/.claude/plans/hey-i-have-a-magical-lagoon.md` (historical decision record; v2)
- Memory: `~/.claude/projects/-Users-saikhadloya/memory/cbp_cross_*.md`
- Reference scraper this project adapts: `~/Downloads/data/scraper/`
- User: sai@adalat.ai (Adalat.ai — AI legal-tech, customs-classification copilot)
