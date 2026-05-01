"""Stage A: discover all matching CROSS rulings via /api/search and fetch their full detail JSON.

Resumable: skips ruling numbers whose JSON file already exists. Run as many times as needed.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import click
from tqdm import tqdm

from lib import http_client, storage

DEFAULT_QUERY = (
    '"Category: Classification" AND NOT "Explanatory Notes" '
    'AND "General Rules of Interpretation"'
)


async def discover(client, term: str, page_size: int) -> list[dict]:
    """Walk the search-results pagination sequentially. Returns full listing array."""
    listings: list[dict] = []
    page = 1
    pbar = tqdm(desc="search pages", unit="page")
    while True:
        data = await http_client.fetch_search_page(client, term=term, page=page, page_size=page_size)
        batch = data.get("rulings", [])
        total = data.get("totalHits", 0)
        if page == 1:
            pbar.total = -(-total // page_size)  # ceil
            pbar.refresh()
        if not batch:
            break
        listings.extend(batch)
        pbar.update(1)
        if len(listings) >= total:
            break
        page += 1
        await asyncio.sleep(1.0)
    pbar.close()
    return listings


def write_listing(listings: list[dict]) -> None:
    out = storage.DATA_DIR / "listing.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in listings:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


async def fetch_one(client, sem: asyncio.Semaphore, ruling_number: str, conn, source_stage: str,
                    counters: dict[str, int]) -> None:
    if storage.is_fetched(ruling_number):
        counters["skipped"] += 1
        return
    async with sem:
        try:
            status, payload, raw = await http_client.fetch_ruling(client, ruling_number)
        except Exception as e:
            counters["failed"] += 1
            storage.append_log({"event": "fetch_failed", "ruling": ruling_number, "error": str(e)})
            return

        if status == 404:
            storage.insert_404(conn, ruling_number, source_stage)
            counters["not_found"] += 1
            return
        if payload is None:
            # parse failure with raw body available
            if raw is not None:
                storage.error_path(ruling_number).write_bytes(raw)
            counters["parse_failed"] += 1
            storage.append_log({"event": "parse_failed", "ruling": ruling_number, "status": status})
            return

        path = storage.ruling_path(ruling_number)
        storage.atomic_write_json(path, payload)
        rel = str(path.relative_to(storage.ROOT))
        storage.upsert_ruling(conn, payload, http_status=200, source_stage=source_stage, json_path=rel)
        counters["ok"] += 1


async def fetch_many(client, conn, ruling_numbers: list[str], concurrency: int, source_stage: str) -> dict[str, int]:
    sem = asyncio.Semaphore(concurrency)
    counters = {"ok": 0, "skipped": 0, "not_found": 0, "parse_failed": 0, "failed": 0}
    tasks = [fetch_one(client, sem, n, conn, source_stage, counters) for n in ruling_numbers]
    pbar = tqdm(total=len(tasks), desc=f"fetch ({source_stage})", unit="ruling", disable=not sys.stdout.isatty())
    for coro in asyncio.as_completed(tasks):
        await coro
        pbar.update(1)
        # commit periodically so a Ctrl-C doesn't lose recent rows
        if pbar.n % 200 == 0:
            conn.commit()
    pbar.close()
    conn.commit()
    return counters


@click.command()
@click.option("--concurrency", type=int, default=10, show_default=True)
@click.option("--query", type=str, default=DEFAULT_QUERY, show_default=False,
              help="CROSS search term. Default: classification rulings citing GRI without EN.")
@click.option("--page-size", type=int, default=500, show_default=True)
@click.option("--limit", type=int, default=None,
              help="Optional: cap how many rulings to fetch (for smoke-testing).")
def main(concurrency: int, query: str, page_size: int, limit: int | None) -> None:
    asyncio.run(_amain(concurrency=concurrency, query=query, page_size=page_size, limit=limit))


async def _amain(concurrency: int, query: str, page_size: int, limit: int | None) -> None:
    storage.init_dirs()
    conn = storage.init_db()

    client = await http_client.make_client()
    try:
        listings = await discover(client, term=query, page_size=page_size)
        click.echo(f"discovered {len(listings)} rulings")
        write_listing(listings)

        ruling_numbers = [r["rulingNumber"] for r in listings]
        if limit:
            ruling_numbers = ruling_numbers[:limit]
            click.echo(f"limited to first {limit} for this run")

        counters = await fetch_many(client, conn, ruling_numbers, concurrency=concurrency, source_stage="A")
        click.echo(f"stage A done: {counters}")
    finally:
        await client.aclose()
        conn.close()


if __name__ == "__main__":
    main()
