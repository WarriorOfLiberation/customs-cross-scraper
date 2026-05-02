"""Stage C (Task C): for the SAME 250-case seeded sample as stage_b, use Gemma to extract
(product, heading, reasoning, citations) tuples from each ruling.

Many CBP classification rulings cover multiple products with different HTSUS classifications;
each product yields one tuple. The `heading` field is the final classified heading from the
ruling's metadata `tariffs` array (we pass this to Gemma as the authoritative universe of valid
headings). The `reasoning` is a concise summary of WHY this heading applies, and `citations` is
a list of citation labels (GRI references, prior rulings, heading numbers, court cases, etc.)
that support the reasoning.

Output: per-ruling JSON at `data/tuples/{rulingNumber}.json` + one row per tuple in the SQLite
`tuples` table.
"""
from __future__ import annotations

import asyncio
import datetime
import json
import sqlite3
import sys
from pathlib import Path

import click
from tqdm import tqdm

from lib import gemma, storage
from stage_b import sample_rulings  # same seed → same 250 sample

TUPLES_DIR = storage.DATA_DIR / "tuples"

SYSTEM_PROMPT = """You are an expert in U.S. customs classification analysis.

Given the verbatim text of a CBP ruling and its authoritative `valid_headings` list (the
ground-truth tariffs from the ruling's metadata), you extract ONE tuple per distinct product the
ruling classifies. Each tuple has four fields: `product`, `heading`, `reasoning`, `citations`.

# Hard rules

1. **`heading` MUST appear VERBATIM in `valid_headings`.** Copy the exact string. No paraphrase,
   no truncation, no reformatting (`9019.10.20` is not the same as `9019.10.2000` or `9019`). If
   no `valid_headings` entry plausibly applies to a product, do NOT invent one — emit an empty
   `tuples` array and add a top-level `notes` field explaining why.

2. **One tuple per distinct PRODUCT, not per heading.** A revocation ruling that classifies BOTH
   "Spa Covers" and "Spa Cover Lifters" under the SAME heading `9019.10.20` produces TWO tuples
   (one per product) with the same `heading`. Conversely, a "set" classification (like a
   battery+charger combo) is ONE product with ONE tuple, even though it has multiple components.

3. **`reasoning` is 3-6 sentences, plain English.** Cover, in order: the controlling GRI; any
   key Chapter/Section/General Notes; the essential-character analysis if GRI 3(b) applies; the
   key prior-ruling and court-case precedent the ruling relies on; the conclusion at the
   subheading level. No bullet points. No copying long stretches of the ruling verbatim.

4. **`citations` lists labels EXACTLY AS THEY APPEAR in the ruling text.** Use "GRI 3(b)" not
   "gri_3b". Use "HQ H336180" not "H336180". Use "Bauerhin Techs. Ltd. P'ship. v. United States"
   not a slug. Use "EN(VIII) to GRI 3(b)" verbatim if that's how the ruling cites it. Include
   only citations that genuinely support THIS product's reasoning — not every authority the
   ruling mentions.

# Worked examples

## Example 1 — H336180 (multi-product revocation; two products, same heading)

valid_headings: ["9019.10.20"]
Ruling reasons that spa covers are PARTS of massage apparatus (heading 9019) under the
Willoughby/Pompeo parts test, and spa cover lifters are ACCESSORIES under Rollerblade.

Expected output:
```json
{"tuples": [
  {
    "product": "Spa Covers",
    "heading": "9019.10.20",
    "reasoning": "Spa covers are classified as parts of portable spas under heading 9019 pursuant to GRI 1 and Note 2(b) to Chapter 90. They satisfy the Willoughby integral-constituent test because the apparatus cannot reach standard operating temperature without them, and the Pompeo dedicated-use test because they are designed for a specific spa model. Note 2(u) to Chapter 39 and Note 1(h) to Section XV exclude headings 3924 and 7616 respectively. By GRI 6, the correct subheading is 9019.10.20 (mechano-therapy appliances; massage apparatus; parts and accessories thereof).",
    "citations": ["GRI 1", "GRI 6", "Note 2(b) to Chapter 90", "Note 2(u) to Chapter 39", "heading 9019", "9019.10.20", "United States v. Willoughby Camera Stores, Inc.", "United States v. Pompeo", "Bauerhin Techs. Ltd. P'ship. v. United States", "NY 817807", "NY 817397"]
  },
  {
    "product": "Spa Cover Lifters",
    "heading": "9019.10.20",
    "reasoning": "Spa cover lifters are accessories to portable spas under heading 9019 pursuant to GRI 1 and Note 2(b) to Chapter 90. They are not parts (the Willoughby/Pompeo tests fail because a cover can be removed without a lifter), but they qualify as accessories under Rollerblade because they are directly connected to the spa body and bear a direct relationship to the primary article. No applicable heading exists in Chapters 84, 85, or 91 because the lifter transmits energy via the user, not a mechanical mechanism. By GRI 6, the correct subheading is 9019.10.20.",
    "citations": ["GRI 1", "GRI 6", "Note 2(b) to Chapter 90", "heading 9019", "9019.10.20", "Rollerblade, Inc. v. United States", "Bauerhin Techs. Ltd. P'ship. v. United States", "NY N334409"]
  }
]}
```

## Example 2 — H342925 (set classification; one tuple even though set has battery + charger)

valid_headings: ["8504.40.95", "9903.88.03"]
Ruling holds that a battery+charger set is a GRI 3(b) retail set whose essential character is
imparted by the charger, classified under 8504.40.95 with Section 301 secondary duty 9903.88.03.

Expected output:
```json
{"tuples": [
  {
    "product": "20 Volt – 4.0Ah Rechargeable Lithium-Ion Battery Pack and Battery Charger Set (Model CB5196B-11)",
    "heading": "8504.40.95",
    "reasoning": "The battery and charger are prima facie classifiable in separate headings (8507 and 8504), are put up together for a specific need, and are retail-ready, qualifying as a GRI 3(b) retail set. GRI 3(a) does not resolve classification because each heading covers only part of the set. Under GRI 3(b), guided by EN(VIII) to GRI 3(b), the charger imparts essential character: the proprietary battery cannot accept charge from any other source, and prior rulings HQ 968226 and HQ 968171 establish that the charger is the longer-lived, indispensable component while the battery is consumable. By GRI 6, the correct subheading is 8504.40.95 (static converters, other), with Section 301 additional duty under 9903.88.03 per U.S. Note 20 to Subchapter III, Chapter 99.",
    "citations": ["GRI 1", "GRI 3(a)", "GRI 3(b)", "EN(VIII) to GRI 3(b)", "heading 8504", "heading 8507", "8504.40.95", "9903.88.03", "T.D. 89-80", "HQ 968226", "HQ 968171", "Alcan Food Packaging (Shelbyville) v. United States", "Home Depot USA, Inc. v. United States"]
  }
]}
```

## Example 3 — N358979 (NY simple, two similar products with same heading)

valid_headings: ["7615.10.9100"]
Two sprinklers, both composite (aluminum dominant by weight); same essential-character analysis.

Expected output:
```json
{"tuples": [
  {
    "product": "3-Arm metal telescoping sprinkler on metal step spike (Orbit no. 27770)",
    "heading": "7615.10.9100",
    "reasoning": "The sprinkler is a composite of aluminum, polypropylene, zinc, and brass, requiring GRI 3(b) essential character analysis because GRI 1 cannot resolve classification of a multi-material article. Per Explanatory Note (EN) VIII to GRI 3(b), bulk, weight, value, and role determine essential character; the metal components dominate by structure and primary function (spraying). Section XV Note 7 directs that, among multiple base metals, classification follows the metal predominating by weight, which is aluminum. Heading 8424 is excluded because the sprinkler operates on water pressure, not a mechanical mechanism. The article is therefore classified as a household article of aluminum under subheading 7615.10.9100.",
    "citations": ["GRI 1", "GRI 3(b)", "Explanatory Note (EN) VIII to GRI 3(b)", "Section XV, Note 7", "heading 8424", "7615.10.9100"]
  },
  {
    "product": "MAX rotating sprinkler (Orbit no. 56071)",
    "heading": "7615.10.9100",
    "reasoning": "Same composite-good GRI 3(b) analysis as the 3-Arm sprinkler. The ABS plastic, aluminum, zinc, and brass components form a multi-material article that GRI 1 cannot resolve. Aluminum predominates by weight, satisfying Section XV Note 7 for a base-metal classification. Heading 8424 is excluded because rotation is pressure-driven, not mechanical. Classified as a household article of aluminum under subheading 7615.10.9100.",
    "citations": ["GRI 1", "GRI 3(b)", "Section XV, Note 7", "heading 8424", "7615.10.9100"]
  }
]}
```

# Output

Return STRICT JSON only — no prose, no markdown fences:

{"tuples": [
  {"product": "...", "heading": "...", "reasoning": "...", "citations": ["...", "..."]},
  ...
]}"""

USER_PROMPT_TEMPLATE = """Ruling number: {ruling_number}
Ruling date: {ruling_date}
Subject: {subject}
Valid headings (authoritative ground-truth tariffs from metadata): {valid_headings}

--- BEGIN RULING TEXT ---
{text}
--- END RULING TEXT ---

Extract one (product, heading, reasoning, citations) tuple per distinct product.
Respond with the JSON object only."""

TUPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "tuples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "product": {"type": "string"},
                    "heading": {"type": "string"},
                    "reasoning": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["product", "heading", "reasoning", "citations"],
            },
        }
    },
    "required": ["tuples"],
}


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
    out_path = TUPLES_DIR / f"{ruling_number}.json"
    if out_path.exists() and not force:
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

    valid_headings = payload.get("tariffs", []) or []
    user_prompt = USER_PROMPT_TEMPLATE.format(
        ruling_number=ruling_number,
        ruling_date=(payload.get("rulingDate") or "")[:10],
        subject=payload.get("subject", ""),
        valid_headings=json.dumps(valid_headings),
        text=text,
    )

    async with sem_gemma:
        try:
            data = await gemma_client.chat_json(
                SYSTEM_PROMPT, user_prompt,
                schema=TUPLE_SCHEMA, max_tokens=4096, temperature=0.0,
            )
        except Exception as e:
            counters["gemma_failed"] += 1
            storage.append_log({"event": "gemma_tuple_failed", "ruling": ruling_number, "error": str(e)})
            return

    tuples = data.get("tuples", [])
    if not tuples:
        counters["no_tuples"] += 1
        return

    out_payload = {
        "ruling_number": ruling_number,
        "ruling_date": payload.get("rulingDate"),
        "subject": payload.get("subject"),
        "valid_headings": valid_headings,
        "model": "gemma (vLLM)",
        "extracted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tuples": tuples,
    }
    TUPLES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False))
    tmp.replace(out_path)

    # Insert into SQLite (delete prior rows for this ruling first if force)
    if force:
        conn.execute("DELETE FROM tuples WHERE ruling_number=?", (ruling_number,))
    rows = []
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for i, t in enumerate(tuples):
        rows.append(
            (
                ruling_number,
                i,
                t.get("product", ""),
                t.get("heading", ""),
                t.get("reasoning", ""),
                json.dumps(t.get("citations", []), ensure_ascii=False),
                seed,
                now,
            )
        )
    conn.executemany(
        """INSERT OR REPLACE INTO tuples
           (ruling_number, tuple_idx, product, heading, reasoning, citations_json, seed, extracted_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    counters["ok"] += 1


@click.command()
@click.option("--seed", type=int, required=True, help="Use the SAME seed as stage_b for the same 250.")
@click.option("--n", type=int, default=250, show_default=True)
@click.option("--concurrency", type=int, default=4, show_default=True)
@click.option("--base-url", type=str, default=gemma.DEFAULT_BASE_URL, show_default=True)
@click.option("--model", type=str, default=gemma.DEFAULT_MODEL, show_default=True)
@click.option("--force", is_flag=True, help="Re-extract rulings that already have a tuples file.")
@click.option("--complete-only", is_flag=True,
              help="Only process rulings whose stage_b bundle has zero missing references in MANIFEST.md.")
def main(seed: int, n: int, concurrency: int, base_url: str, model: str, force: bool,
         complete_only: bool) -> None:
    asyncio.run(_amain(seed=seed, n=n, concurrency=concurrency,
                       base_url=base_url, model=model, force=force, complete_only=complete_only))


async def _amain(seed: int, n: int, concurrency: int, base_url: str, model: str, force: bool,
                 complete_only: bool = False) -> None:
    storage.init_dirs()
    TUPLES_DIR.mkdir(parents=True, exist_ok=True)
    conn = storage.init_db()

    rulings_to_process = sample_rulings(conn, seed, n)
    if complete_only:
        before = len(rulings_to_process)
        def _has_no_missing(rn: str) -> bool:
            manifest = Path(storage.DATA_DIR) / "bundles" / rn / "MANIFEST.md"
            if not manifest.exists():
                return False
            return "| missing |" not in manifest.read_text()
        rulings_to_process = [rn for rn in rulings_to_process if _has_no_missing(rn)]
        click.echo(f"--complete-only: {before} sampled → {len(rulings_to_process)} with no missing refs")
    else:
        click.echo(f"sampled {len(rulings_to_process)} rulings (seed={seed}, n={n})")
    if not rulings_to_process:
        return

    client = gemma.GemmaClient(base_url=base_url, model=model)
    if not await client.health():
        click.echo(f"WARNING: Gemma server at {base_url} did not respond to /models — proceeding anyway")

    sem_gemma = asyncio.Semaphore(concurrency)
    counters = {"ok": 0, "skipped": 0, "no_local_json": 0, "empty_text": 0,
                "gemma_failed": 0, "no_tuples": 0}

    pbar = tqdm(total=len(rulings_to_process), desc="stage_c tuples", unit="ruling",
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

    click.echo(f"stage C done: {counters}")
    total_tuples = conn.execute("SELECT COUNT(*) FROM tuples WHERE seed=?", (seed,)).fetchone()[0]
    distinct_rulings = conn.execute(
        "SELECT COUNT(DISTINCT ruling_number) FROM tuples WHERE seed=?", (seed,)
    ).fetchone()[0]
    click.echo(f"  total tuples: {total_tuples} across {distinct_rulings} rulings")
    conn.close()


if __name__ == "__main__":
    main()
