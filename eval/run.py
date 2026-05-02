"""Eval: measure whether an LLM can predict the HTSUS heading for a product
given the ground-truth supporting references fetched in Stage B.

For every tuple in data/tuples/ whose bundle has no missing refs (MANIFEST.md
contains no "| missing |"), we send:
  - the product description
  - the full text of every references/*.md file in the bundle

and ask the model to return {heading, reasoning}.  We then compare the predicted
heading to the ground-truth heading from the tuple and report exact-match and
4-digit-prefix-match accuracy.

Usage:
  uv run python eval/run.py --limit 5          # smoke test (5 tuples)
  uv run python eval/run.py                    # full run (~190 tuples)
  uv run python eval/run.py --model openai/gpt-4o-mini
"""
from __future__ import annotations

import asyncio
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any

import click
import httpx
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
TUPLES_DIR = ROOT / "data" / "tuples"
BUNDLES_DIR = ROOT / "data" / "bundles"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

DEFAULT_MODEL = "google/gemma-4-26B-A4B-it"

CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "heading": {"type": "string"},
        "reasoning": {"type": "string"},
    },
    "required": ["heading", "reasoning"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a U.S. customs classification expert. \
Given a product description and a set of reference materials (HTSUS schedule excerpts, \
GRI rules, CFR regulations, and prior CBP rulings), classify the product to the correct \
HTSUS subheading.

Return STRICT JSON only — no prose, no markdown fences:
{"heading": "<exact HTSUS subheading>", "reasoning": "<Chain of thought style reasoning on how you deduced this conclusion in about 150 tokens. >"}"""

USER_PROMPT_TEMPLATE = """Product: {product}
Ruling subject: {subject}

--- REFERENCE MATERIALS ---
{refs_text}
--- END REFERENCES ---

Classify this product to the correct HTSUS subheading."""


# ---------------------------------------------------------------------------
# .env loader (no python-dotenv dependency)
# ---------------------------------------------------------------------------

def _load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


# ---------------------------------------------------------------------------
# OpenRouter async client
# ---------------------------------------------------------------------------

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
VLLM_BASE_URL = os.environ.get("GEMMA_BASE_URL", "http://localhost:8005/v1")


class LLMClient:
    def __init__(self, api_key: str, model: str, base_url: str, timeout: float = 600.0) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        # vLLM servers run plain HTTP; OpenRouter is HTTPS
        self._is_local = "localhost" in base_url or "127.0.0.1" in base_url
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat_json(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any],
        retries: int = 3,
    ) -> tuple[dict[str, Any], int, int]:
        """Return (parsed_json, input_tokens, output_tokens). Raises on exhausted retries."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
        }
        if self._is_local:
            # vLLM: json_object mode + guided_json for schema enforcement
            body["response_format"] = {"type": "json_object"}
            body["guided_json"] = schema
        else:
            # OpenRouter / OpenAI: structured outputs via json_schema
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "classification", "schema": schema, "strict": True},
            }
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                r = await self._client.post("/chat/completions", json=body)
                r.raise_for_status()
                resp = r.json()
                content = resp["choices"][0]["message"]["content"]
                usage = resp.get("usage", {})
                in_tok = usage.get("prompt_tokens", 0)
                out_tok = usage.get("completion_tokens", 0)
                return json.loads(content), in_tok, out_tok
            except json.JSONDecodeError as e:
                last_err = e
                if attempt < retries - 1:
                    body["messages"][0]["content"] = (
                        system + "\n\nIMPORTANT: respond with VALID JSON only. No prose, no markdown."
                    )
                    await asyncio.sleep(1)
            except (httpx.HTTPError, KeyError) as e:
                last_err = e
                if attempt < retries - 1:
                    await asyncio.sleep(2 * (attempt + 1))
        raise RuntimeError(f"OpenRouter call failed after {retries} attempts: {last_err}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_refs(rn: str) -> str:
    refs_dir = BUNDLES_DIR / rn / "references"
    if not refs_dir.exists():
        return ""
    parts = []
    for f in sorted(refs_dir.iterdir()):
        parts.append(f"=== {f.name} ===\n{f.read_text(errors='replace')}")
    return "\n\n".join(parts)


def load_eval_items(limit: int | None = None, min_year: int | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    skipped_year = 0
    for tf in sorted(TUPLES_DIR.glob("*.json")):
        rn = tf.stem
        manifest = BUNDLES_DIR / rn / "MANIFEST.md"
        if not manifest.exists() or "| missing |" in manifest.read_text():
            continue
        payload = json.loads(tf.read_text())
        if min_year is not None:
            ruling_date = payload.get("ruling_date") or ""
            year = int(ruling_date[:4]) if len(ruling_date) >= 4 and ruling_date[:4].isdigit() else 0
            if year < min_year:
                skipped_year += 1
                continue
        refs_text = _load_refs(rn)
        for t in payload.get("tuples", []):
            items.append({
                "ruling_number": rn,
                "product": t["product"],
                "truth_heading": t["heading"],
                "subject": payload.get("subject", ""),
                "ruling_date": (payload.get("ruling_date") or "")[:10],
                "refs_text": refs_text,
            })
        if limit is not None and len(items) >= limit:
            break
    if skipped_year:
        click.echo(f"--min-year={min_year}: skipped {skipped_year} rulings dated before {min_year}")
    if limit is not None:
        items = items[:limit]
    return items


# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------

def _digits(code: str) -> str:
    """Strip dots from an HTSUS code: '8537.10.90' → '853710.90' ... → '85371090'"""
    return code.replace(".", "")

def _prefix_match(truth: str, predicted: str, n: int) -> bool:
    return _digits(truth)[:n] == _digits(predicted)[:n]


# ---------------------------------------------------------------------------
# Per-item processor
# ---------------------------------------------------------------------------

async def process_item(
    item: dict[str, Any],
    *,
    client: OpenRouterClient,
    sem: asyncio.Semaphore,
    results: list[dict[str, Any]],
) -> None:
    user_prompt = USER_PROMPT_TEMPLATE.format(
        product=item["product"],
        subject=item["subject"],
        refs_text=item["refs_text"],
    )
    record: dict[str, Any] = {
        "ruling_number": item["ruling_number"],
        "product": item["product"],
        "truth_heading": item["truth_heading"],
        "predicted_heading": None,
        "reasoning": None,
        "exact_match": False,
        "match_8digit": False,
        "match_6digit": False,
        "match_4digit": False,
        "input_tokens": 0,
        "output_tokens": 0,
        "model": client.model,
        "error": None,
    }
    async with sem:
        try:
            data, in_tok, out_tok = await client.chat_json(
                SYSTEM_PROMPT, user_prompt, schema=CLASSIFICATION_SCHEMA
            )
            predicted = data.get("heading", "").strip()
            record["predicted_heading"] = predicted
            record["reasoning"] = data.get("reasoning", "")
            record["input_tokens"] = in_tok
            record["output_tokens"] = out_tok
            record["exact_match"] = predicted == item["truth_heading"]
            record["match_8digit"] = _prefix_match(item["truth_heading"], predicted, 8)
            record["match_6digit"] = _prefix_match(item["truth_heading"], predicted, 6)
            record["match_4digit"] = _prefix_match(item["truth_heading"], predicted, 4)
        except Exception as e:
            record["error"] = str(e)

    results.append(record)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@click.command()
@click.option("--model", default=DEFAULT_MODEL, show_default=True, help="Model name.")
@click.option("--base-url", default=None, help=f"API base URL. Defaults to VLLM_BASE_URL ({VLLM_BASE_URL}) for local models, OpenRouter for others.")
@click.option("--concurrency", default=5, show_default=True, help="Parallel API calls.")
@click.option("--limit", default=None, type=int, help="Max tuples to evaluate (for smoke testing).")
@click.option("--min-year", default=None, type=int, help="Skip rulings dated before this year (e.g. 2002).")
@click.option("--output", default=None, type=click.Path(), help="Override result JSONL path.")
@click.option("--force", is_flag=True, help="Re-run even if output file already exists.")
def main(model: str, base_url: str | None, concurrency: int, limit: int | None, min_year: int | None, output: str | None, force: bool) -> None:
    _load_dotenv()

    # Resolve base_url: explicit flag > env > default based on model prefix
    if base_url is None:
        is_openrouter_model = "/" in model and not model.startswith("google/gemma")
        base_url = OPENROUTER_BASE_URL if is_openrouter_model else VLLM_BASE_URL

    is_local = "localhost" in base_url or "127.0.0.1" in base_url
    if is_local:
        api_key = os.environ.get("OPENROUTER_API_KEY", "EMPTY")
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            click.echo("ERROR: OPENROUTER_API_KEY not set in environment or .env", err=True)
            sys.exit(1)

    click.echo(f"Backend: {base_url}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = model.replace("/", "_").replace(".", "-")
    year_suffix = f"_from{min_year}" if min_year is not None else ""
    out_path = Path(output) if output else RESULTS_DIR / f"{ts}_{model_slug}{year_suffix}.jsonl"
    summary_path = out_path.with_name(out_path.stem + "_summary.json")

    if out_path.exists() and not force:
        click.echo(f"Output already exists: {out_path}  (use --force to re-run)")
        sys.exit(0)

    items = load_eval_items(limit=limit, min_year=min_year)
    click.echo(f"Loaded {len(items)} tuples from complete bundles  (model={model})")
    if not items:
        click.echo("Nothing to evaluate.")
        return

    asyncio.run(_amain(items, api_key=api_key, model=model, base_url=base_url, min_year=min_year,
                       concurrency=concurrency, out_path=out_path, summary_path=summary_path))


async def _amain(
    items: list[dict[str, Any]],
    *,
    api_key: str,
    model: str,
    base_url: str,
    min_year: int | None,
    concurrency: int,
    out_path: Path,
    summary_path: Path,
) -> None:
    client = LLMClient(api_key=api_key, model=model, base_url=base_url)
    sem = asyncio.Semaphore(concurrency)
    results: list[dict[str, Any]] = []

    pbar = tqdm(total=len(items), desc="eval", unit="tuple", disable=not sys.stdout.isatty())
    try:
        tasks = [
            process_item(item, client=client, sem=sem, results=results)
            for item in items
        ]
        for coro in asyncio.as_completed(tasks):
            await coro
            pbar.update(1)
    finally:
        pbar.close()
        await client.aclose()

    # Write JSONL (one record per line, in input order for readability)
    results_by_ruling = {(r["ruling_number"], r["product"]): r for r in results}
    ordered = [
        results_by_ruling[(item["ruling_number"], item["product"])]
        for item in items
        if (item["ruling_number"], item["product"]) in results_by_ruling
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _print_and_save_summary(ordered, model=model, min_year=min_year, out_path=out_path, summary_path=summary_path)


def _print_and_save_summary(
    results: list[dict[str, Any]],
    *,
    model: str,
    min_year: int | None,
    out_path: Path,
    summary_path: Path,
) -> None:
    evaluated = [r for r in results if r["error"] is None]
    errors = [r for r in results if r["error"] is not None]
    exact   = sum(1 for r in evaluated if r["exact_match"])
    m8      = sum(1 for r in evaluated if r["match_8digit"])
    m6      = sum(1 for r in evaluated if r["match_6digit"])
    m4      = sum(1 for r in evaluated if r["match_4digit"])
    n_eval  = len(evaluated)
    total   = len(results)

    in_total  = sum(r["input_tokens"] for r in evaluated)
    out_total = sum(r["output_tokens"] for r in evaluated)

    def _pct(n: int) -> str:
        return f"{n/n_eval*100:.1f}%" if n_eval else "n/a"

    click.echo(f"\nEvaluated {total} tuples  (model={model})")
    if n_eval:
        click.echo(f"  Exact  (10-digit): {exact:3d} / {n_eval}  ({_pct(exact)})")
        click.echo(f"  Match   (8-digit): {m8:3d} / {n_eval}  ({_pct(m8)})")
        click.echo(f"  Match   (6-digit): {m6:3d} / {n_eval}  ({_pct(m6)})")
        click.echo(f"  Match   (4-digit): {m4:3d} / {n_eval}  ({_pct(m4)})")
    else:
        click.echo("  No results.")
    click.echo(f"  Errors:            {len(errors):3d} / {total}  ({len(errors)/total*100:.1f}%)")
    click.echo(f"  Input tokens:   {in_total:,}  (mean {in_total//n_eval if n_eval else 0:,}/call)")
    click.echo(f"  Output tokens:  {out_total:,}  (mean {out_total//n_eval if n_eval else 0:,}/call)")
    click.echo(f"\nResults: {out_path}")

    def _stat(n: int) -> dict:
        return {"count": n, "pct": round(n / n_eval * 100, 1) if n_eval else 0.0}

    summary = {
        "model": model,
        "min_year": min_year,
        "run_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_tuples": total,
        "evaluated": n_eval,
        "errors": len(errors),
        "exact_match":   _stat(exact),
        "match_8digit":  _stat(m8),
        "match_6digit":  _stat(m6),
        "match_4digit":  _stat(m4),
        "tokens": {
            "input_total": in_total,
            "output_total": out_total,
            "input_mean_per_call": in_total // n_eval if n_eval else 0,
            "output_mean_per_call": out_total // n_eval if n_eval else 0,
        },
        "results_file": str(out_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    click.echo(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
