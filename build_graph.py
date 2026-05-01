"""build_graph: build the typed CBP-to-CBP citation graph from Stage A's fetched JSONs,
degree-1-expand by fetching cited rulings not yet in the store, and compute the
`incomplete_citation_network` flag for source_stage='A' rulings.

No LLM. No regex on body text. Cheap, deterministic, runs over all 6,820. Idempotent.

Phases (all run by default; skip selectively with flags):
  G1: ruling-to-ruling typed edges from server metadata (relatedRulings, revokes, modifies, ...)
  G2: identify cited CBP rulings not yet fetched
  G3: fetch the remainder (and re-build edges over them)
  G4: resolve flags + compute incomplete_citation_network for source_stage='A' rulings

Run after stage_a; required before sampling for stage_b/stage_c (which filter on the flag).
"""
from __future__ import annotations

import asyncio
import sys

import click
from tqdm import tqdm

from lib import http_client, storage
from stage_a import fetch_many

EDGE_FIELDS = [
    ("relatedRulings", "references"),
    ("revokes", "revokes"),
    ("modifies", "modifies"),
    ("revokedBy", "revoked_by"),
    ("modifiedBy", "modified_by"),
]


def build_edges_for_ruling(conn, payload: dict) -> None:
    citing = payload.get("rulingNumber")
    if not citing:
        return
    edges: list[tuple[str, str, str]] = []
    for field, label in EDGE_FIELDS:
        for cited in payload.get(field) or []:
            if cited and cited != citing:
                edges.append((citing, cited, label))
    if edges:
        conn.executemany(
            "INSERT OR IGNORE INTO ruling_citations (citing, cited, edge_label) VALUES (?, ?, ?)",
            edges,
        )


def build_edges(conn, ruling_numbers: list[str]) -> int:
    n = 0
    for rn in tqdm(ruling_numbers, desc="building edges", unit="ruling",
                   disable=not sys.stdout.isatty()):
        payload = storage.load_ruling_json(rn)
        if payload is None:
            continue
        build_edges_for_ruling(conn, payload)
        n += 1
        if n % 500 == 0:
            conn.commit()
    conn.commit()
    return n


def stage_a_ruling_numbers(conn) -> list[str]:
    rows = conn.execute(
        "SELECT ruling_number FROM rulings WHERE source_stage='A' AND http_status=200"
    ).fetchall()
    return [r[0] for r in rows]


def cited_but_unfetched(conn) -> list[str]:
    rows = conn.execute(
        """
        SELECT DISTINCT cited FROM ruling_citations
        WHERE cited NOT IN (SELECT ruling_number FROM rulings WHERE http_status=200)
        """
    ).fetchall()
    return [r[0] for r in rows]


def resolve_and_flag(conn) -> None:
    conn.execute(
        """
        UPDATE ruling_citations
        SET resolved = CASE WHEN EXISTS (
            SELECT 1 FROM rulings r
            WHERE r.ruling_number = ruling_citations.cited AND r.http_status = 200
        ) THEN 1 ELSE 0 END
        """
    )
    conn.execute(
        """
        UPDATE rulings
        SET incomplete_citation_network = CASE WHEN EXISTS (
            SELECT 1 FROM ruling_citations
            WHERE citing = rulings.ruling_number AND resolved = 0
        ) THEN 1 ELSE 0 END
        WHERE source_stage = 'A'
        """
    )
    conn.commit()


@click.command()
@click.option("--concurrency", type=int, default=10, show_default=True)
@click.option("--skip-fetch", is_flag=True, help="Skip G3 (network fetch of cited-but-unfetched rulings).")
@click.option("--skip-edges", is_flag=True, help="Skip G1 (graph edge build from JSONs).")
def main(concurrency: int, skip_fetch: bool, skip_edges: bool) -> None:
    asyncio.run(_amain(concurrency=concurrency, skip_fetch=skip_fetch, skip_edges=skip_edges))


async def _amain(concurrency: int, skip_fetch: bool, skip_edges: bool) -> None:
    storage.init_dirs()
    conn = storage.init_db()

    if not skip_edges:
        rns = stage_a_ruling_numbers(conn)
        click.echo(f"G1: building edges over {len(rns)} Stage-A rulings")
        build_edges(conn, rns)

    if not skip_fetch:
        to_fetch = cited_but_unfetched(conn)
        click.echo(f"G2: {len(to_fetch)} cited rulings need fetching")
        if to_fetch:
            client = await http_client.make_client()
            try:
                counters = await fetch_many(client, conn, to_fetch, concurrency=concurrency, source_stage="B")
                click.echo(f"  G3 fetch counters: {counters}")
            finally:
                await client.aclose()
            click.echo("rebuilding edges over newly fetched rulings")
            build_edges(conn, to_fetch)

    click.echo("G4: resolving citation flags")
    resolve_and_flag(conn)

    edges = conn.execute(
        "SELECT edge_label, COUNT(*) FROM ruling_citations GROUP BY edge_label"
    ).fetchall()
    click.echo(f"  edge counts: {dict(edges)}")
    flag = conn.execute(
        "SELECT incomplete_citation_network, COUNT(*) FROM rulings WHERE source_stage='A' GROUP BY 1"
    ).fetchall()
    click.echo(f"  incomplete-network distribution: {dict(flag)}")
    conn.close()


if __name__ == "__main__":
    main()
