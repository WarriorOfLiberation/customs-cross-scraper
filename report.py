"""Post-pipeline summary across rulings, citation graph, bundles (Stage B), and tuples (Stage C).

Usage:
  python report.py                # whole pipeline summary
  python report.py --ruling H336180   # per-ruling breakdown
  python report.py --seed 42      # only stage_b/stage_c entries from this seed
"""
from __future__ import annotations

import json

import click

from lib import storage


@click.command()
@click.option("--ruling", type=str, default=None, help="Show per-ruling breakdown.")
@click.option("--seed", type=int, default=None, help="Filter bundle/tuple stats to this seed.")
def main(ruling: str | None, seed: int | None) -> None:
    conn = storage.init_db()

    # rulings table
    total_a = conn.execute("SELECT COUNT(*) FROM rulings WHERE source_stage='A'").fetchone()[0]
    total_b = conn.execute("SELECT COUNT(*) FROM rulings WHERE source_stage='B'").fetchone()[0]
    ok_count = conn.execute("SELECT COUNT(*) FROM rulings WHERE http_status=200").fetchone()[0]
    nf_count = conn.execute("SELECT COUNT(*) FROM rulings WHERE http_status=404").fetchone()[0]
    click.echo(f"rulings: stage_a={total_a}, stage_b_expansion={total_b}, "
               f"http_200={ok_count}, http_404={nf_count}")

    # citation graph
    edges = conn.execute(
        "SELECT edge_label, COUNT(*) FROM ruling_citations GROUP BY edge_label ORDER BY 2 DESC"
    ).fetchall()
    click.echo("\nruling_citations by edge_label:")
    for label, n in edges:
        click.echo(f"  {label:14s} {n}")
    resolved = conn.execute(
        "SELECT resolved, COUNT(*) FROM ruling_citations GROUP BY resolved"
    ).fetchall()
    click.echo(f"  resolved/unresolved: {dict(resolved)}")
    flag = conn.execute(
        "SELECT incomplete_citation_network, COUNT(*) FROM rulings "
        "WHERE source_stage='A' GROUP BY 1"
    ).fetchall()
    click.echo(f"  incomplete_citation_network distribution (stage A): {dict(flag)}")

    # bundles (Stage B)
    seed_clause = "WHERE seed=?" if seed is not None else ""
    seed_args = (seed,) if seed is not None else ()
    bundle_rows = conn.execute(
        f"SELECT status, COUNT(*) FROM bundles {seed_clause} GROUP BY status", seed_args
    ).fetchall()
    if bundle_rows:
        click.echo(f"\nstage_b bundles{f' (seed={seed})' if seed else ''}:")
        for status, n in bundle_rows:
            click.echo(f"  {status:14s} {n}")
        agg = conn.execute(
            f"SELECT AVG(citation_count), AVG(references_resolved), AVG(references_missing) "
            f"FROM bundles {seed_clause}", seed_args
        ).fetchone()
        if agg[0] is not None:
            click.echo(f"  avg per ruling: {agg[0]:.1f} citations, "
                       f"{agg[1]:.1f} resolved, {agg[2]:.1f} missing")

    # tuples (Stage C)
    tuple_rows = conn.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT ruling_number) FROM tuples {seed_clause}", seed_args
    ).fetchone()
    if tuple_rows[0]:
        click.echo(f"\nstage_c tuples{f' (seed={seed})' if seed else ''}: "
                   f"{tuple_rows[0]} tuples across {tuple_rows[1]} rulings")
        avg = conn.execute(
            f"SELECT AVG(c) FROM (SELECT COUNT(*) c FROM tuples {seed_clause} GROUP BY ruling_number)",
            seed_args
        ).fetchone()[0]
        if avg:
            click.echo(f"  avg tuples/ruling: {avg:.2f}")
        heads = conn.execute(
            f"SELECT heading, COUNT(*) FROM tuples {seed_clause} GROUP BY heading "
            f"ORDER BY 2 DESC LIMIT 10", seed_args
        ).fetchall()
        click.echo("  top 10 headings:")
        for h, n in heads:
            click.echo(f"    {h:14s} {n}")

    if ruling:
        _per_ruling(conn, ruling)

    conn.close()


def _per_ruling(conn, ruling: str) -> None:
    click.echo(f"\n--- {ruling} ---")
    meta = conn.execute(
        "SELECT subject, ruling_date, categories, http_status, source_stage, "
        "incomplete_citation_network FROM rulings WHERE ruling_number=?", (ruling,)
    ).fetchone()
    if not meta:
        click.echo("not in DB")
        return
    click.echo(f"subject: {meta[0]}")
    click.echo(f"date: {meta[1]}, categories: {meta[2]}, status: {meta[3]}, "
               f"stage: {meta[4]}, incomplete: {meta[5]}")

    edges = conn.execute(
        "SELECT edge_label, cited, resolved FROM ruling_citations WHERE citing=? "
        "ORDER BY edge_label, cited", (ruling,)
    ).fetchall()
    if edges:
        click.echo("\noutgoing edges:")
        for label, cited, r in edges:
            click.echo(f"  [{label}] {cited} (resolved={r})")

    incoming = conn.execute(
        "SELECT edge_label, citing FROM ruling_citations WHERE cited=? "
        "ORDER BY edge_label", (ruling,)
    ).fetchall()
    if incoming:
        click.echo("\nincoming edges:")
        for label, citing in incoming:
            click.echo(f"  [{label}] cited by {citing}")

    bundle = conn.execute(
        "SELECT bundle_dir, citation_count, references_resolved, references_missing, status, seed "
        "FROM bundles WHERE ruling_number=?", (ruling,)
    ).fetchone()
    if bundle:
        click.echo(f"\nstage_b bundle: {bundle[0]}")
        click.echo(f"  citations={bundle[1]}, resolved={bundle[2]}, missing={bundle[3]}, "
                   f"status={bundle[4]}, seed={bundle[5]}")

    tuples = conn.execute(
        "SELECT tuple_idx, product, heading, citations_json FROM tuples "
        "WHERE ruling_number=? ORDER BY tuple_idx", (ruling,)
    ).fetchall()
    if tuples:
        click.echo("\nstage_c tuples:")
        for idx, product, heading, cj in tuples:
            cits = json.loads(cj) if cj else []
            click.echo(f"  [{idx}] {heading} — {product}")
            click.echo(f"        cites: {cits}")


if __name__ == "__main__":
    main()
