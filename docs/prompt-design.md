# Prompt Design — Stage B and Stage C

## Why prompts have heavy few-shot examples

The first iteration of both prompts described the output format abstractly (per-type rules,
JSON shape) and trusted the model to follow the rules. Smoke testing against gold-standard
extractions from real CBP rulings revealed:

- Gemma produces `8537.10.20` (with dots) instead of the prompt's specified `8537_10_20`
- Gemma leaves prefixes in: `HQ 071823` instead of just `071823`
- Gemma can't recognize footnote-bleed (`HQ 9540611` should be `954061`) without an example
- Gemma emits three separate entries for `EN VIII`, `EN(VIII)`, `Explanatory Note (VIII)` of
  the same note — without seeing them collapsed in an example, it doesn't know they're equivalent
- Gemma routes `Section XV` to `hts_chapter` (because Roman → number conversion is intuitive)
  even though Section XV spans Chapters 72-83

Few-shot examples let the model SEE the canonical output for the trickiest cases, including
explicit notes saying "these three forms collapse to one entry" and "footnote 1 is stripped."

## Two-layer defense: prompt + dispatcher normalization

Even with few-shot examples, Gemma's output drifts. We don't want to retry-loop on prompt
violations because that wastes inference time.

The defense is two-layered:
1. **Prompt with examples** — pushes Gemma toward canonical format ~85% of the time
2. **[lib/normalize.py](../lib/normalize.py)** — rewrites Gemma's `normalized_id` per type
   before the dispatcher routes it. Handles dotted-vs-underscore, prefix stripping, footnote
   bleed, court-case slug recomputation, etc.

The normalizer is deterministic and tested against 20+ "dirty input" cases. If it can't
recover a canonical form, the citation falls through to a `write_missing` stub (consumer sees
a clear "couldn't normalize" note rather than a silent drop).

## Stage B prompt structure (citation extraction)

```
1. Role + task statement (1 sentence)
2. Allowed types and normalized_id rules (per-type)
   - Each type has 1-3 example raw→normalized mappings inline
   - Format guards (footnote bleed, range citations, EN variants) explicit per type
3. What NOT to extract (with examples)
4. Three worked examples covering:
   - Multi-product revocation (H336180): GRI + USC + court cases + prior rulings
   - Set classification (H342925): three EN variants for same note + footnote bleed
   - Composite product (N358979): range CFR + Section XV + EN authority paragraph
5. Output contract (STRICT JSON, no prose, no markdown)
6. Reminder: be exhaustive, dedupe by (type, normalized_id), prefer entry-with-notes over silent drop
```

The schema in `CITATION_SCHEMA` enforces:
- `type` ∈ enum of allowed types
- Required: `type`, `raw_string`, `normalized_id`
- Optional: `notes`

vLLM's `guided_json` extra makes this a hard constraint at decode time.

## Stage C prompt structure (tuple extraction)

```
1. Role + task statement
2. Hard rules (numbered):
   1. heading MUST appear verbatim in valid_headings
   2. One tuple per distinct PRODUCT, not per heading
   3. reasoning is 3-6 sentences, plain English
   4. citations use formats AS THEY APPEAR in ruling text (not slugs)
3. Three worked examples covering:
   - Multi-product, same heading (H336180): two tuples, both 9019.10.20
   - Set classification (H342925): one tuple even though set has battery+charger
   - Similar products, same heading (N358979): two tuples, demonstrates "per product"
4. Output contract (STRICT JSON)
```

The schema in `TUPLE_SCHEMA` enforces:
- `tuples` is an array of objects
- Each tuple requires `product`, `heading`, `reasoning`, `citations`
- `citations` is an array of strings

## How to iterate on prompts

If Stage B/C output quality is poor in real runs:

1. **Run `make stage-b SEED=42 --concurrency 1` on a tiny sample** (override `--n` to 5).
2. Read the produced `data/bundles/{N}/citations.json` and compare against
   [docs/gold-rulings.md](gold-rulings.md). The gold extractions for the 5 reference rulings
   tell you what SHOULD have been produced.
3. Identify the format-divergence pattern (e.g. "Gemma is using `gri_3_b` instead of `gri_3b`").
4. **Fix order**: try the normalizer first (cheap, deterministic). Only modify the prompt if
   the divergence is too varied for the normalizer to handle.
5. If you change the prompt, re-run on the same 5 rulings. The normalizer's smoke test
   ([lib/normalize.py](../lib/normalize.py)'s docstring shows the patterns) ensures regressions
   are caught.

## Adding a new citation type

If you discover a citation type the prompt doesn't cover (e.g. CBP Informed Compliance
Publications, "ICP"):

1. Add the type to `CITATION_SCHEMA["properties"]["citations"]["items"]["properties"]["type"]
   ["enum"]` in [stage_b.py](../stage_b.py)
2. Add a prompt rule for it (1 paragraph + 1 example raw→normalized)
3. Add a `_norm_<type>` function in [lib/normalize.py](../lib/normalize.py) and register it in
   `_NORMALIZERS`
4. Add a fetcher in [lib/sources.py](../lib/sources.py) (real fetcher if scrapable, stub if not)
5. Add a dispatch branch in `dispatch_fetch()` in [stage_b.py](../stage_b.py)
6. Add a `_filename_for` rule if the new type needs custom filename grouping

## Adding a worked example

The cheapest way to improve prompt quality is to add another worked example. Pick a ruling
that demonstrates a NEW format variant or edge case (not redundant with existing examples), add
its full citation list and tuples to the relevant `SYSTEM_PROMPT` in
[stage_b.py](../stage_b.py) or [stage_c.py](../stage_c.py).

Keep total prompt token count in mind — each example adds ~500-1000 tokens. Gemma 3n E4B has a
context window of 32K, so we have headroom for 5-6 worked examples per prompt before token
pressure becomes an issue with long ruling bodies.
