"""Stage B (Task B): for a 250-case seeded sample of Stage-A rulings with incomplete=False,
use Gemma (local vLLM, OpenAI-compat) to identify EVERY citation in the ruling body, then
fetch each citation's verbatim text from the right upstream source. Output a per-ruling
bundle directory with citations.json + references/*.md + entry.json + MANIFEST.md.

Adopts the bundle layout, YAML-front-matter .md format, and source-fetcher tier-fallbacks
from `~/Downloads/data/scraper/` (deterministic regex was replaced with Gemma here).

Run order:
  1. stage_a.py        — fetch all matching CROSS rulings
  2. build_graph.py    — typed graph + degree-1 expansion + incomplete_flag
  3. stage_b.py        — THIS: Gemma extraction + bundle assembly for 250 sampled rulings
  4. stage_c.py        — tuple extraction for same 250 rulings
"""
from __future__ import annotations

import asyncio
import datetime
import json
import random
import sqlite3
import sys
from pathlib import Path

import click
from tqdm import tqdm

from lib import gemma, normalize, sources, storage

BUNDLES_DIR = storage.DATA_DIR / "bundles"
GRI_CACHE_DIR = storage.DATA_DIR / "gri_cache"

# ============================================================
# Gemma prompt
# ============================================================
SYSTEM_PROMPT = """You are a legal-citation extractor for U.S. customs (CBP) rulings.

Given the verbatim text of a CBP ruling, identify EVERY citation to a legal authority and return
them as JSON. Each citation has a `type`, the raw text exactly as it appeared (`raw_string`), a
canonical `normalized_id` we can look the source up by, and optional `notes`.

# Allowed types and `normalized_id` rules

- `prior_ruling` — another CBP ruling. id = BARE ruling number, NO prefix.
   • Modern: `H249299` (HQ H-prefix), `N123456` (NY N-prefix). Keep the letter, drop "HQ "/"NY ".
   • Legacy: bare 6-digit like `071823`, `954061`, `817807`. May appear with `HQ`, `NY`, `HRL`,
     `NYRL`, `DD`, `G`-prefix in raw text — strip the prefix in normalized_id.
   • Footnote bleed: in PDF-extracted text a footnote superscript fuses to the ID (e.g.
     `HQ 9540611` where the real ID is `954061` and `1` is the footnote marker). When you see
     a 7-digit numeric ID, strip the trailing digit in normalized_id but keep the original in
     raw_string.

- `hts` — HTSUS heading or subheading or full statistical code. id = digits joined with
   underscores, no dots.
   • Full code `8537.10.20` → `8537_10_20`
   • 4+2 short form `subheading 7318.23` → `7318_23`
   • 4-digit `heading 8537` → `8537`
   • HTSUSA legacy suffix means the same code — normalize identically.

- `hts_chapter` — HTSUS Chapter. id = `chapter_NN` (zero-padded). Examples: "Chapter 85" →
   `chapter_85`. NOTE: "Section XV" is NOT Chapter 15 — see `hts_section` below.

- `hts_section` — HTSUS Section (Roman numeral, spans multiple chapters). id =
   `section_<lowercase_roman>`. Example: "Section XV" → `section_xv`. Use this type, NOT
   `hts_chapter`, when the citation is a Section reference.

- `usc` — U.S. Code section. id = `TITLE_SECTION` or `TITLE_SECTION_SUB`, lowercased.
   • `19 U.S.C. § 1625(c)` → `19_1625_c`
   • `19 U.S.C. 1625(c)(1)` → `19_1625_c_1` (no § symbol; multi-level subsection)
   • `Section 625(c)(1) of the Tariff Act of 1930` referring to the SAME statute → emit ONE entry
     using the USC form (`19_1625_c_1`); the Tariff Act section number is only a cross-reference.

- `cfr` — Code of Federal Regulations. id = `TITLE_PART` or `TITLE_PART_SECTION`.
   • `19 C.F.R. § 174.24` → `19_174_24`
   • `19 CFR 177` → `19_177` (Part-level; no section)
   • `Part 177 of the Customs Regulations` → `19_177` (Title 19 implied)
   • Range cite `19 C.F.R. §§ 102.1 through 102.18` → emit ONE entry for the lowest section in
     the range with notes="range citation".

- `gri` — General Rule of Interpretation. id = `gri_N` or `gri_Na`.
   • `GRI 1` → `gri_1`
   • `GRI 3(b)` → `gri_3b`
   • Range like "GRIs 2 through 6" → ONE entry `gri_2` with notes="range reference".

- `treasury_decision` — Treasury Decision. id = `YY_NNNN`. `T.D. 89-80` → `89_80`.

- `explanatory_note` — WCO Harmonized System Explanatory Note. id depends on what's cited:
   • Sub-note to a GRI: `EN VIII to GRI 3(b)` → `en_gri_3b_viii`. The note number (Roman numeral)
     comes LAST. The same note is sometimes written `EN(VIII) to GRI 3(b)` or
     `Explanatory Note (VIII) to GRI 3(b)` — all three normalize identically.
   • Heading-level: `EN 85.37` → `en_85_37`
   • Chapter-level: `Explanatory Notes to Chapter 85` → `en_chapter_85`
   • Generic body reference like "the Explanatory Notes provide..." → skip unless a specific
     EN is identified.

- `court_case` — federal court opinion. id = lowercased `plaintiff_v_defendant` slug (you may
   leave this approximate; the pipeline recomputes a clean slug from raw_string).
   • Full first cite: `Bauerhin Techs. Ltd. P'ship. v. United States, 110 F.3d 774 (Fed. Cir. 1997)`
     → raw_string is the FULL line including the reporter; id = `bauerhin_techs_ltd_pship_v_united_states`
   • Short-form like `Bauerhin, 110 F.3d at 778` → SAME case as the full first cite — emit ONE
     entry only (deduplicate).
   • Cross-reporter (e.g. CIT decision affirmed by CAFC): emit ONE entry covering the litigation.

- `other` — any other legal authority worth capturing: HTSUS Additional U.S. Notes, Chapter
   Notes, Section Notes, General Notes, public laws (`Pub. L. 116-113`), Federal Register
   citations standing alone (`86 FR 35566`), named treatises, internal CBP procedures.
   id = short alphanumeric slug.

# What NOT to extract

- Duty rates ("19.8% ad valorem"). Numeric percentages are not citations.
- Federal Register page numbers when they're part of a T.D. citation (`54 Fed. Reg. 35127` after
   `T.D. 89-80` — emit ONLY the T.D., not a separate FR entry).
- Boilerplate phrasing like "The Harmonized System Explanatory Notes" without a specific note.
- The ruling's OWN classification (the heading the ruling itself assigns) is NOT a separate
   citation — it's the conclusion. Emit prior_ruling/court/CFR/etc. that SUPPORT the conclusion.

# Worked examples

## Example 1 — H336180 (HQ revocation, multi-product, GRI + USC + court cases + prior rulings)

A line from the body:
> "In accordance with 19 U.S.C. § 1625(c), this ruling will become effective..."
> "See Bauerhin Techs. Ltd. P'ship. v. United States (Bauerhin), 110 F.3d 774 (Fed. Cir. 1997)."
> "See Rollerblade, Inc. v. United States, 24 C.I.T. 812, 815-819 (2000), aff'd, 282 F.3d 1349 (Fed. Cir. 2002))."
> "By application of GRI 1 and Note 2(b) to Chapter 90..."
> "Pursuant to Section 625(c)(1), Tariff Act of 1930 (19 U.S.C. 1625(c)(1)), this ruling revokes NY N334409..."

Expected partial output:
```json
{"citations": [
  {"type": "prior_ruling", "raw_string": "NY N334409", "normalized_id": "N334409", "notes": "revoked by this ruling"},
  {"type": "prior_ruling", "raw_string": "NY 817807", "normalized_id": "817807", "notes": ""},
  {"type": "hts", "raw_string": "9019.10.20", "normalized_id": "9019_10_20", "notes": ""},
  {"type": "hts", "raw_string": "heading 9019", "normalized_id": "9019", "notes": ""},
  {"type": "hts_chapter", "raw_string": "Chapter 90", "normalized_id": "chapter_90", "notes": ""},
  {"type": "usc", "raw_string": "19 U.S.C. § 1625(c)", "normalized_id": "19_1625_c", "notes": ""},
  {"type": "usc", "raw_string": "19 U.S.C. 1625(c)(1)", "normalized_id": "19_1625_c_1", "notes": "same statute, with subsection"},
  {"type": "gri", "raw_string": "GRI 1", "normalized_id": "gri_1", "notes": ""},
  {"type": "court_case", "raw_string": "Bauerhin Techs. Ltd. P'ship. v. United States, 110 F.3d 774 (Fed. Cir. 1997)", "normalized_id": "bauerhin_techs_ltd_pship_v_united_states", "notes": ""},
  {"type": "court_case", "raw_string": "Rollerblade, Inc. v. United States, 24 C.I.T. 812 (2000), aff'd, 282 F.3d 1349 (Fed. Cir. 2002)", "normalized_id": "rollerblade_inc_v_united_states", "notes": ""},
  {"type": "other", "raw_string": "Note 2(b) to Chapter 90", "normalized_id": "chapter_90_note_2b", "notes": "HTSUS chapter note"}
]}
```

## Example 2 — H342925 (HQ, set classification, GRI 3(b) essential character, three EN format variants)

A line from the body:
> "EN VIII to GRI 3 explains... See also EN(VIII) to GRI 3(b) at... and Explanatory Note (VIII) to GRI 3(b)..."
> "See T.D. 89-80, 54 Fed. Reg. 35127, 35128 (August 23, 1989)."
> "See HQ 9540611, dated May 13, 1993."  ← footnote `1` fused with ruling ID

Expected partial output (note the three EN variants COLLAPSE to one entry; T.D. only is emitted; footnote bleed is stripped):
```json
{"citations": [
  {"type": "explanatory_note", "raw_string": "EN VIII to GRI 3", "normalized_id": "en_gri_3_viii", "notes": "also cited as EN(VIII) to GRI 3(b) and Explanatory Note (VIII) to GRI 3(b)"},
  {"type": "explanatory_note", "raw_string": "EN(VIII) to GRI 3(b)", "normalized_id": "en_gri_3b_viii", "notes": ""},
  {"type": "treasury_decision", "raw_string": "T.D. 89-80", "normalized_id": "89_80", "notes": ""},
  {"type": "prior_ruling", "raw_string": "HQ 9540611", "normalized_id": "954061", "notes": "footnote bleed: trailing 1 is footnote marker"}
]}
```

## Example 3 — N358979 (NY simple, composite product, range CFR cite, EN authority paragraph)

A line from the body:
> "Pursuant to 19 CFR 177.2..."
> "Title 19, Code of Federal Regulations (CFR), Section 177.9(b)(1), provides..."
> "Explanatory Note (EN) VIII to GRI 3(b) explains..."
> "Section XV Note 7 directs..."

Expected partial output:
```json
{"citations": [
  {"type": "cfr", "raw_string": "19 CFR 177.2", "normalized_id": "19_177_2", "notes": ""},
  {"type": "cfr", "raw_string": "Title 19, Code of Federal Regulations (CFR), Section 177.9(b)(1)", "normalized_id": "19_177_9", "notes": "spelled-out form"},
  {"type": "explanatory_note", "raw_string": "Explanatory Note (EN) VIII to GRI 3(b)", "normalized_id": "en_gri_3b_viii", "notes": ""},
  {"type": "hts_section", "raw_string": "Section XV", "normalized_id": "section_xv", "notes": "Note 7 directs metal-by-weight rule"},
  {"type": "other", "raw_string": "Section XV Note 7", "normalized_id": "section_xv_note_7", "notes": "HTSUS section note"}
]}
```

# Output

Return STRICT JSON only — no prose, no markdown fences:

{"citations": [ {"type": "...", "raw_string": "...", "normalized_id": "...", "notes": ""}, ... ]}

Be exhaustive. Deduplicate by (type, normalized_id). If unsure, prefer emitting an entry with
`notes` describing your uncertainty over silently dropping it."""

USER_PROMPT_TEMPLATE = """Extract every citation from this CBP ruling.

Ruling number: {ruling_number}
Ruling date: {ruling_date}

--- BEGIN RULING TEXT ---
{text}
--- END RULING TEXT ---

Respond with the JSON object only."""

CITATION_SCHEMA = {
    "type": "object",
    "properties": {
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "prior_ruling", "hts", "hts_chapter", "hts_section",
                            "usc", "cfr", "gri", "treasury_decision",
                            "explanatory_note", "court_case", "other",
                        ],
                    },
                    "raw_string": {"type": "string"},
                    "normalized_id": {"type": "string"},
                    "notes": {"type": "string"},
                },
                "required": ["type", "raw_string", "normalized_id"],
            },
        }
    },
    "required": ["citations"],
}


# ============================================================
# Sampling
# ============================================================
def sample_rulings(conn: sqlite3.Connection, seed: int, n: int) -> list[str]:
    """Seeded random sample of n Stage-A rulings with incomplete_citation_network=0."""
    rows = conn.execute(
        "SELECT ruling_number FROM rulings "
        "WHERE source_stage='A' AND http_status=200 AND incomplete_citation_network=0 "
        "ORDER BY ruling_number"
    ).fetchall()
    pool = [r[0] for r in rows]
    rng = random.Random(seed)
    if len(pool) <= n:
        return pool
    return sorted(rng.sample(pool, n))


# ============================================================
# Citation → fetcher dispatch
# ============================================================
def _filename_for(citation: dict) -> str:
    """Stable per-citation filename (also serves as dedup key within a ruling)."""
    t = citation["type"]
    nid = sources.safe_filename(citation.get("normalized_id", citation["raw_string"]))
    if t == "hts":
        heading = _heading_from_hts_id(nid)
        if heading is not None:
            return f"hts_{heading}.md"
        # bare chapter number fallback (Gemma emitted e.g. "84" with no full heading)
        chapter = _chapter_from_hts_id(nid)
        if chapter is not None:
            return f"hts_chapter_{chapter:02d}.md"
    if t == "hts_chapter":
        m = nid.replace("chapter_", "")
        try:
            return f"hts_chapter_{int(m):02d}.md"
        except Exception:
            return f"hts_{nid}.md"
    return f"{t}_{nid}.md"


def _heading_from_hts_id(nid: str) -> str | None:
    """Return the 4-digit heading string (e.g. '8537') or None if nid is bare chapter/range."""
    head = nid.split("_", 1)[0]
    try:
        n = int(head)
        if 1000 <= n <= 9999:
            return f"{n:04d}"
    except ValueError:
        pass
    return None


def _chapter_from_hts_id(nid: str) -> int | None:
    head = nid.split("_", 1)[0]
    try:
        n = int(head[:4])
        # Gemma sometimes emits bare 2-digit chapter numbers (e.g. "99", "84") as hts type.
        if 1 <= n <= 99:
            return n
        ch = n // 100
        if 1 <= ch <= 99:
            return ch
    except ValueError:
        pass
    return None


def _ruling_year(ruling_date: str | None) -> int:
    if ruling_date and len(ruling_date) >= 4:
        try:
            return int(ruling_date[:4])
        except ValueError:
            pass
    return datetime.datetime.now().year


def dispatch_fetch(citation: dict, out_path: Path, *, ruling_year: int,
                   local_rulings_dir: Path) -> bool:
    """Run the right fetcher for this citation. Returns True if status='ok'.

    Assumes `citation` has been normalized via lib.normalize.normalize_citation.
    """
    t = citation["type"]
    nid = citation.get("normalized_id", "")
    raw = citation.get("raw_string", "")

    try:
        if t == "prior_ruling":
            return sources.fetch_prior_ruling(nid, out_path, local_dir=local_rulings_dir)
        if t == "hts":
            heading = _heading_from_hts_id(nid)
            if heading is not None:
                return sources.fetch_hts_heading(heading, out_path)
            chapter = _chapter_from_hts_id(nid)
            if chapter is None:
                sources.write_missing(out_path, raw or nid,
                                      "Could not derive chapter from HTS id")
                return False
            return sources.fetch_hts_chapter(chapter, out_path)
        if t == "hts_chapter":
            num = nid.replace("chapter_", "")
            try:
                return sources.fetch_hts_chapter(int(num), out_path)
            except ValueError:
                sources.write_missing(out_path, raw or nid, "Could not parse chapter number")
                return False
        if t == "hts_section":
            sources.write_missing(
                out_path, raw or nid,
                "HTSUS Sections (Roman-numeral spans across chapters) have no per-section "
                "API; refer to the HTSUS Section Notes published with the relevant chapters.",
            )
            return False
        if t == "usc":
            parts = nid.split("_")
            if len(parts) >= 2 and parts[0].isdigit():
                return sources.fetch_usc(parts[0], parts[1], out_path)
            sources.write_missing(out_path, raw or nid, "Malformed USC id (expected TITLE_SECTION)")
            return False
        if t == "cfr":
            parts = nid.split("_")
            if len(parts) >= 2 and parts[0].isdigit():
                return sources.fetch_cfr(parts[0], parts[1], ruling_year, out_path)
            sources.write_missing(out_path, raw or nid, "Malformed CFR id (expected TITLE_PART[_SECTION])")
            return False
        if t == "gri":
            return sources.fetch_gri(out_path, GRI_CACHE_DIR)
        if t == "treasury_decision":
            return sources.fetch_treasury_decision(nid, out_path)
        if t == "explanatory_note":
            return sources.fetch_explanatory_note(raw or nid, out_path)
        if t == "court_case":
            return sources.fetch_court_case(raw or nid, out_path)
        return sources.fetch_other(raw or nid, out_path)
    except Exception as e:
        sources.write_missing(out_path, raw or nid, f"Fetcher exception: {type(e).__name__}: {e}")
        return False


# ============================================================
# Bundle assembly
# ============================================================
def assemble_bundle(ruling_payload: dict, citations: list[dict], bundle_dir: Path,
                    *, fetched_status: dict[str, str]) -> dict:
    ref_dir = bundle_dir / "references"
    files = sorted(p.name for p in ref_dir.iterdir()) if ref_dir.exists() else []
    resolved = sum(1 for f in files if fetched_status.get(f) == "ok")
    missing = len(files) - resolved

    by_type: dict[str, int] = {}
    for c in citations:
        by_type[c["type"]] = by_type.get(c["type"], 0) + 1

    entry = {
        "ruling_number": ruling_payload["rulingNumber"],
        "ruling_id": ruling_payload.get("id"),
        "ruling_date": ruling_payload.get("rulingDate"),
        "subject": ruling_payload.get("subject"),
        "categories": ruling_payload.get("categories"),
        "collection": ruling_payload.get("collection"),
        "url": ruling_payload.get("url", ""),
        "ground_truth_tariffs": ruling_payload.get("tariffs", []),
        "metadata_relatedRulings": ruling_payload.get("relatedRulings", []),
        "full_text": ruling_payload.get("text", ""),
        "citation_count": len(citations),
        "citations_by_type": by_type,
        "references_resolved": resolved,
        "references_missing": missing,
        "reference_files": [f"references/{f}" for f in files],
        "pipeline": {
            "extraction_model": "gemma (vLLM)",
            "retrieval_model": "deterministic-http",
            "assembled_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    }
    (bundle_dir / "entry.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False))

    cit_payload = {
        "ruling_number": ruling_payload["rulingNumber"],
        "extraction_model": "gemma (vLLM)",
        "citations": citations,
        "summary": {"by_type": by_type, "total": len(citations)},
    }
    (bundle_dir / "citations.json").write_text(json.dumps(cit_payload, indent=2, ensure_ascii=False))

    # MANIFEST.md
    lines = [
        f"# {ruling_payload['rulingNumber']} References — MANIFEST",
        "",
        f"**Subject:** {ruling_payload.get('subject', '')}",
        f"**Date:** {(ruling_payload.get('rulingDate') or '')[:10]}",
        f"**Collection:** {ruling_payload.get('collection', '')}",
        f"**Ground-truth tariffs:** {', '.join(ruling_payload.get('tariffs', []))}",
        "",
        f"**Citations extracted:** {len(citations)}",
        f"**References:** {len(files)} ({resolved} verbatim / {missing} missing)",
        "",
        "## Citations by type",
        "",
    ]
    for t, n in sorted(by_type.items(), key=lambda x: -x[1]):
        lines.append(f"- `{t}`: {n}")
    lines.extend(["", "## Reference files", "", "| File | Status |", "|---|---|"])
    for f in files:
        lines.append(f"| `references/{f}` | {fetched_status.get(f, '?')} |")
    (bundle_dir / "MANIFEST.md").write_text("\n".join(lines) + "\n")

    return entry


# ============================================================
# Per-ruling pipeline
# ============================================================
async def process_ruling(
    ruling_number: str,
    *,
    gemma_client: gemma.GemmaClient,
    sem_gemma: asyncio.Semaphore,
    seed: int,
    force: bool,
    conn: sqlite3.Connection,
    counters: dict[str, int],
) -> None:
    bundle_dir = BUNDLES_DIR / ruling_number
    if bundle_dir.exists() and (bundle_dir / "entry.json").exists() and not force:
        counters["skipped"] += 1
        return

    payload = storage.load_ruling_json(ruling_number)
    if payload is None:
        counters["no_local_json"] += 1
        return

    text = payload.get("text") or ""
    if not text:
        counters["empty_text"] += 1
        return

    # 1. Gemma citation extraction
    user_prompt = USER_PROMPT_TEMPLATE.format(
        ruling_number=ruling_number,
        ruling_date=(payload.get("rulingDate") or "")[:10],
        text=text,
    )
    async with sem_gemma:
        try:
            data = await gemma_client.chat_json(
                SYSTEM_PROMPT, user_prompt,
                schema=CITATION_SCHEMA, max_tokens=8192, temperature=0.0,
            )
        except Exception as e:
            counters["gemma_failed"] += 1
            storage.append_log({"event": "gemma_failed", "ruling": ruling_number, "error": str(e)})
            conn.execute(
                "INSERT OR REPLACE INTO bundles (ruling_number, bundle_dir, seed, citation_count, "
                "references_resolved, references_missing, built_at, status) VALUES (?, ?, ?, 0, 0, 0, ?, 'gemma_failed')",
                (ruling_number, str(bundle_dir.relative_to(storage.ROOT)), seed,
                 datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            return

    raw_citations = data.get("citations", [])

    # Normalize Gemma's `normalized_id` to canonical form per type before dispatch.
    # Handles dots→underscores, prefix stripping, footnote bleed, court-case slug recomputation, etc.
    normalized = normalize.normalize_all(
        [c for c in raw_citations if c.get("type") and c.get("raw_string")]
    )

    # Dedup by stable filename (chapter-collapsed for HTS)
    seen: dict[str, dict] = {}
    deduped: list[dict] = []
    for c in normalized:
        if not c.get("normalized_id"):
            c["normalized_id"] = sources.safe_filename(c["raw_string"], 40)
        fname = _filename_for(c)
        if fname in seen:
            continue
        seen[fname] = c
        deduped.append(c)

    # 2. Fetch each citation's source via thread pool (urllib is blocking)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = bundle_dir / "references"
    if force and ref_dir.exists():
        for p in ref_dir.iterdir():
            p.unlink()
    ref_dir.mkdir(parents=True, exist_ok=True)

    ruling_year = _ruling_year(payload.get("rulingDate"))
    local_rulings = storage.RULINGS_DIR

    fetched_status: dict[str, str] = {}
    for c in deduped:
        fname = _filename_for(c)
        out_path = ref_dir / fname
        ok = await asyncio.to_thread(
            dispatch_fetch, c, out_path, ruling_year=ruling_year, local_rulings_dir=local_rulings
        )
        fetched_status[fname] = "ok" if ok else "missing"

    # 3. Assemble entry.json + MANIFEST.md
    entry = assemble_bundle(payload, deduped, bundle_dir, fetched_status=fetched_status)

    conn.execute(
        "INSERT OR REPLACE INTO bundles (ruling_number, bundle_dir, seed, citation_count, "
        "references_resolved, references_missing, built_at, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ruling_number,
            str(bundle_dir.relative_to(storage.ROOT)),
            seed,
            entry["citation_count"],
            entry["references_resolved"],
            entry["references_missing"],
            datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "ok",
        ),
    )
    counters["ok"] += 1


# ============================================================
# CLI
# ============================================================
@click.command()
@click.option("--seed", type=int, required=True, help="Seed for reproducible sampling.")
@click.option("--n", type=int, default=250, show_default=True, help="Number of rulings to sample.")
@click.option("--concurrency", type=int, default=4, show_default=True,
              help="Concurrent ruling pipelines (each does 1 Gemma call + N fetches).")
@click.option("--base-url", type=str, default=gemma.DEFAULT_BASE_URL, show_default=True)
@click.option("--model", type=str, default=gemma.DEFAULT_MODEL, show_default=True)
@click.option("--force", is_flag=True, help="Re-process rulings that already have a bundle.")
def main(seed: int, n: int, concurrency: int, base_url: str, model: str, force: bool) -> None:
    asyncio.run(_amain(seed=seed, n=n, concurrency=concurrency,
                       base_url=base_url, model=model, force=force))


async def _amain(seed: int, n: int, concurrency: int, base_url: str, model: str, force: bool) -> None:
    storage.init_dirs()
    BUNDLES_DIR.mkdir(parents=True, exist_ok=True)
    GRI_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    conn = storage.init_db()

    rulings_to_process = sample_rulings(conn, seed, n)
    click.echo(f"sampled {len(rulings_to_process)} rulings (seed={seed}, n={n})")

    if not rulings_to_process:
        click.echo("nothing to process")
        return

    client = gemma.GemmaClient(base_url=base_url, model=model)
    if not await client.health():
        click.echo(f"WARNING: Gemma server at {base_url} did not respond to /models — proceeding anyway")

    sem_gemma = asyncio.Semaphore(concurrency)
    counters = {"ok": 0, "skipped": 0, "no_local_json": 0, "empty_text": 0, "gemma_failed": 0}

    pbar = tqdm(total=len(rulings_to_process), desc="stage_b bundles", unit="ruling",
                disable=not sys.stdout.isatty())
    try:
        tasks = [process_ruling(rn, gemma_client=client, sem_gemma=sem_gemma,
                                seed=seed, force=force, conn=conn, counters=counters)
                 for rn in rulings_to_process]
        for coro in asyncio.as_completed(tasks):
            await coro
            pbar.update(1)
            if pbar.n % 10 == 0:
                conn.commit()
        conn.commit()
    finally:
        pbar.close()
        await client.aclose()

    click.echo(f"stage B done: {counters}")
    summary = conn.execute(
        "SELECT status, COUNT(*) FROM bundles WHERE seed=? GROUP BY status", (seed,)
    ).fetchall()
    click.echo(f"  bundle status: {dict(summary)}")
    conn.close()


if __name__ == "__main__":
    main()
