# Gold-Standard Rulings for Prompt Design and Testing

Five CBP rulings I deep-read to produce the few-shot examples baked into the Stage B and C
prompts. Each captures a distinct extraction challenge. Use these when iterating on prompts —
expand the few-shot library by adding more from this set, or as ground-truth fixtures for
prompt-eval scripts.

The body text of each is at `data/rulings/{N}.json[text]` (run `make stage-a` first to fetch).

## H336180 — HQ revocation, multi-product, single heading

**Why this matters**: Single ruling classifies BOTH "Spa Covers" and "Spa Cover Lifters" under
the same heading `9019.10.20`. Gold tuples have two entries — same heading, different products.
This validates Stage C's "one tuple per PRODUCT, not per heading" rule.

**Citations to extract**:
- 4 prior rulings: `NY N334409` (revoked), `NY 817807` (revoked), `NY 817397` (modified), `NY N034893`
- HTS: `9019.10.20`, `7616.99.51`, `3924.90.55`, `6307`, `heading 9019`
- HTS chapters: 39, 84, 85, 90, 91
- USC: `19 U.S.C. § 1625(c)` AND `19 U.S.C. 1625(c)(1)` (same statute, two precision levels;
  emit both)
- GRI: 1, 6, "GRIs 2 through 6" (range — collapse to one entry)
- Court cases: Bauerhin Techs. Ltd. P'ship., United States v. Willoughby Camera Stores,
  United States v. Pompeo, Rollerblade

**Format gotchas demonstrated**:
- "NY 817807" / "NY 817397" — bare 6-digit numbers WITHOUT the letter prefix (legacy NY format)
- "Bauerhin, 110 F.3d at 778 (quoting Willoughby, 21 C.C.P.A. at 324)" — two short-form cites
  in one sentence (model must dedupe to the full first cites already extracted)
- "Pursuant to Section 625(c)(1), Tariff Act of 1930 (19 U.S.C. 1625(c)(1))" — Tariff Act
  Section number cross-references USC; emit USC form only

## N358979 — NY simple, two similar products, range CFR cite

**Why this matters**: Two sprinklers, same essential-character analysis (composite goods, GRI
3(b), aluminum predominates by Section XV Note 7 weight rule). Demonstrates similar-product
multi-tuple output.

**Citations to extract**:
- HTS: `7615.10.9100`, `7615.91.0000`, `heading 8424`
- Section XV (NOT Chapter 15 — `hts_section` type with `section_xv` id)
- GRI: 1, 3(b)
- EN: "Explanatory Note (EN) VIII to GRI 3(b)" — single canonical form `en_gri_3b_viii`
- CFR: `19 CFR 177.2`, `Title 19, Code of Federal Regulations (CFR), Section 177.9(b)(1)`,
  `Part 177 of the Customs and Border Protection Regulations (19 C.F.R. 177)`

**Format gotchas demonstrated**:
- "Section XV" — Roman-numeral HTSUS Section, NOT Chapter 15. Use `hts_section` type.
- "Part 177 of the Customs and Border Protection Regulations" — Part-level CFR with prose intro;
  Title 19 implied
- Same Part 177 cited at three granularities (Part, §177.2, §177.9(b)(1)) — three distinct
  entries in `in_text_citations`-equivalent table, not one

## H342925 — HQ set classification, three EN format variants, footnote bleed

**Why this matters**: A single ruling cites `EN VIII to GRI 3` AND `EN(VIII) to GRI 3(b)` AND
`Explanatory Note (VIII) to GRI 3(b)` — all referring to the same note. The normalizer must
collapse to one canonical id (`en_gri_3b_viii`).

Also has the footnote-bleed disaster: `HQ 9540611` (real ID `954061` + footnote `1`),
`HQ H2492992` (real `H249299` + footnote `2`), `NY N3068413` (real `N306841` + footnote `3`).
The PDF text-extraction fuses footnote superscripts to the IDs.

**Citations to extract** (partial — full list in old subagent report):
- 19 prior rulings spanning bare 6-digit, H-prefix, N-prefix, G-prefix
- HTS: `8504.40.95`, `9903.88.03`, `heading 8504`, `heading 8507`
- GRI: 1, 2(b), 3, 3(a), 3(b), 3(c)
- EN: three variants of `en_gri_3b_viii`
- T.D. 89-80
- Court cases: Alcan Food Packaging, Structural Indus., Home Depot

**Format gotchas demonstrated**:
- Footnote bleed: 7-digit ruling IDs that should be 6-digit
- T.D. 89-80 cited with Federal Register: `54 Fed. Reg. 35127, 35128 (Aug. 23, 1989)` — emit
  ONLY the T.D., NOT a separate FR entry
- Set classification: battery + charger is ONE product (one tuple), not two (essential
  character imparted by charger)

## H355020 — HQ, GRI 3(b) essential character, CFR range citation

**Why this matters**: Heavy CFR usage including a range (`19 C.F.R. §§ 102.1 through 102.18 and
102.20`) — model must emit ONE entry for the lowest section in the range, not 19 separate ones.

**Citations to extract** (partial):
- HTS: `3926.90.10`, `3926.90.99`, `7318.23.00`, `subheading 7318.23`, `heading 3926`
- GRI: 1, 2(a), 2(b), 3, 3(a), 3(b), 6
- USC: `19 U.S.C. § 1304(a)`, `19 U.S.C. § 4511(a)`
- CFR: Parts 134, 102, 177; sections 134.1(b), 102.11, 102.21, 177.9(b)(1)
- CFR range: `19 C.F.R. §§ 102.1 through 102.18 and 102.20` → `19_102_1` with notes
- Court case: United States v. Friedlaender & Co. (the `&` → `_and_` slug rule)
- Public Law: `Pub. L. 116-113, 134 Stat. 11, 14`
- General Note: `General Note (GN) 11` (USMCA implementing note — type `other`)

**Format gotchas demonstrated**:
- CFR range citations
- "Friedlaender & Co." — `&` becomes `_and_` in court_case slug
- General Note vs Chapter Note vs Additional U.S. Note — distinct legal authorities, all type
  `other` with descriptive notes

## 956876 — HQ 1985 legacy, HRL prefix and pre-CBP wording

**Why this matters**: Pre-2003 ruling using legacy "Customs Regulations" name (before CBP) and
"HRL" prefix for headquarters letters. Tests that the prefix-stripping in the normalizer
handles HRL alongside HQ/NY. Also tests that "HTSUSA" suffix normalizes the same as modern
"HTSUS".

**Citations to extract**:
- Prior rulings: `DD 898365` (district ruling — DD prefix), `HRL 951080`, `HRL 953459`,
  `HRL 954714`
- HTS: `4202.92.9035`, `4202.92.9040`, `4202.92.3030`, `4202.92.4500` (HTSUSA suffix — same
  codes as modern)
- GRI: `GRI's` (apostrophe-s plural — 1985 typography)
- USC: `19 U.S.C. 1625(c)(1)` (no § symbol)
- CFR: `section 177.9(d)(1), Customs Regulations (19 CFR 177.9(d)(1))` — old "Customs
  Regulations" label
- Other: `Additional U.S. Note 1 to Chapter 42`, `Pub. L. 103-182, 107 Stat. 2057`, `textile
  category 870`

**Format gotchas demonstrated**:
- HRL/DD/G prefixes
- "GRI's" with apostrophe-s plural
- HTSUSA legacy suffix (same code, different label)
- "Customs Regulations" pre-CBP label (post-2003 = "CBP Regulations")
- Additional U.S. Notes are NOT regular Chapter Notes — distinct authority type

## Citation format taxonomy (reference)

### Prior ruling prefix variants
- `HQ H249299` — modern HQ H-prefix
- `NY N123456` — modern NY N-prefix
- `HQ 954061` — legacy bare 6-digit with HQ prefix
- `NY 817807` — legacy bare 6-digit with NY prefix
- `HRL 951080` — pre-1994 headquarters format (Headquarters Ruling Letter)
- `DD 898365` — district directorate ruling
- `NY G87863` — transition-era NY G-prefix
- Footnote bleed: `HQ 9540611` (real `954061`)

### CFR variants (all reference 19 C.F.R. Part 177)
- `19 C.F.R. § 174.24` (with periods, with §)
- `19 C.F.R. 177` (with periods, no §, Part-level)
- `19 CFR 177.2` (no periods)
- `Title 19, Code of Federal Regulations (CFR), Section 177.9(b)(1)` (spelled out)
- `Part 177 of the Customs and Border Protection Regulations` (Part-level prose)
- `19 C.F.R. §§ 102.1 through 102.18` (range)

### EN variants (same note, three forms in H342925)
- `EN VIII to GRI 3`
- `EN(VIII) to GRI 3(b)`
- `Explanatory Note (VIII) to GRI 3(b)`
All → `en_gri_3b_viii`

### USC variants
- `19 U.S.C. § 1625(c)` (with §)
- `19 U.S.C. 1625(c)(1)` (no §, multi-level subsection)
- `Section 625(c)(1) of the Tariff Act of 1930` — same statute via cross-reference
