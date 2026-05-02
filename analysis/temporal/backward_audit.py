"""Q3: Audit backward-in-time citation edges.

Earlier the explore agent said 62% of `references` edges cite *backwards in time*
(citing.year < cited.year). That's structurally impossible for a strict-precedent
graph; we need to verify it isn't a date-extraction bug.

Two-step audit:
  1. Quantify: how many edges have BOTH endpoints with parseable dates? Of those,
     how many are backward, forward, same-day?
  2. Sample 50 backward edges; pull the citing ruling text, find the cited
     ruling number in it (string-match), grab ±200 chars context. Write to TSV
     for manual eyeball.

Output:
  outputs/tables/temporal_orientation.csv  per-edge-type counts (forward/back/same)
  outputs/tables/backward_audit_sample.tsv  50 sampled edges with text excerpts
  outputs/figures/citation_age_hist.pdf     histogram of (citing.year - cited.year)
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis.load import OUTPUTS, load_graph, load_rulings, parse_year

random.seed(42)

ROOT = Path(__file__).resolve().parent.parent.parent
RULINGS_DIR = ROOT / "data" / "rulings"
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"


def orient(citing_y: int | None, cited_y: int | None) -> str | None:
    if citing_y is None or cited_y is None:
        return None
    if citing_y > cited_y:
        return "forward"
    if citing_y < cited_y:
        return "backward"
    return "same"


def load_ruling_text(rn: str) -> str | None:
    """Read the body text from data/rulings/{rn}.json — fall back to None."""
    p = RULINGS_DIR / f"{rn}.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    # Stage A wraps body under 'text' or sometimes nested
    for k in ("text", "body", "raw_text"):
        if k in data and isinstance(data[k], str) and data[k].strip():
            return data[k]
    return None


def context_around(text: str, needle: str, window: int = 200) -> str | None:
    """Find first occurrence of needle in text and return ±window chars around it."""
    idx = text.find(needle)
    if idx < 0:
        # Try without prefix letters (legacy ruling: '954061' might appear as just '954061')
        digits = "".join(c for c in needle if c.isdigit())
        if digits and digits != needle:
            idx = text.find(digits)
        if idx < 0:
            return None
    start = max(0, idx - window)
    end = min(len(text), idx + len(needle) + window)
    excerpt = text[start:end].replace("\n", " ").replace("\t", " ")
    excerpt = " ".join(excerpt.split())  # collapse whitespace
    return excerpt


def main() -> None:
    G = load_graph()
    df = load_rulings()
    df_keyed = df.set_index("ruling_number")

    # Per-edge orientation
    rows_by_label: dict[str, dict[str, int]] = {}
    age_diffs: list[int] = []
    backward_pool: list[tuple[str, str]] = []
    for u, v, d in G.edges(data=True):
        lbl = d["edge_label"]
        u_year = G.nodes[u].get("year")
        v_year = G.nodes[v].get("year")
        o = orient(u_year, v_year)
        rows_by_label.setdefault(lbl, {"forward": 0, "backward": 0,
                                        "same": 0, "missing_date": 0})
        if o is None:
            rows_by_label[lbl]["missing_date"] += 1
        else:
            rows_by_label[lbl][o] += 1
            if lbl == "references" and u_year and v_year:
                age_diffs.append(u_year - v_year)
                if o == "backward":
                    backward_pool.append((u, v))

    # Write orientation table
    with open(TABLES / "temporal_orientation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edge_label", "forward", "backward", "same",
                    "missing_date", "total", "frac_backward_of_dated"])
        for lbl in sorted(rows_by_label):
            r = rows_by_label[lbl]
            total = sum(r.values())
            dated = r["forward"] + r["backward"] + r["same"]
            frac = r["backward"] / dated if dated else 0
            w.writerow([lbl, r["forward"], r["backward"], r["same"],
                        r["missing_date"], total, f"{frac:.4f}"])

    # Citation-age histogram
    if age_diffs:
        fig, ax = plt.subplots(figsize=(7, 4))
        bins = np.arange(min(age_diffs) - 0.5, max(age_diffs) + 1.5, 1)
        ax.hist(age_diffs, bins=bins, color="steelblue", edgecolor="white")
        ax.axvline(0, color="crimson", linestyle="--", linewidth=1,
                   label="same year")
        median = int(np.median(age_diffs))
        ax.axvline(median, color="darkgreen", linestyle=":", linewidth=1,
                   label=f"median = {median}")
        ax.set_xlabel("citing.year − cited.year (positive = forward / proper precedent)")
        ax.set_ylabel("Number of edges")
        ax.set_title(f"Citation age distribution — references ({len(age_diffs):,} edges)\n"
                     f"forward={sum(1 for d in age_diffs if d > 0):,}  "
                     f"backward={sum(1 for d in age_diffs if d < 0):,}  "
                     f"same-year={sum(1 for d in age_diffs if d == 0):,}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGURES / "citation_age_hist.pdf")
        plt.savefig(FIGURES / "citation_age_hist.png", dpi=150)
        plt.close()

    # ----- Sampled audit: 50 random backward edges, fetch context -----
    sample_n = min(50, len(backward_pool))
    sample = random.sample(backward_pool, sample_n) if backward_pool else []

    audit_rows = []
    for u, v in sample:
        u_year = G.nodes[u].get("year")
        v_year = G.nodes[v].get("year")
        u_text = load_ruling_text(u)
        excerpt = context_around(u_text, v, 200) if u_text else None
        # Try with common prefix variants if direct match fails
        if not excerpt and u_text:
            for prefix in ("HQ ", "NY ", "HRL ", "DD "):
                excerpt = context_around(u_text, prefix + v, 200) or context_around(
                    u_text, prefix + "".join(c for c in v if c.isdigit()), 200)
                if excerpt:
                    break
        u_subj = G.nodes[u].get("subject") or "?"
        v_subj = G.nodes[v].get("subject") or "?"
        audit_rows.append({
            "citing": u,
            "citing_year": u_year or "?",
            "cited": v,
            "cited_year": v_year or "?",
            "year_gap": (u_year - v_year) if (u_year and v_year) else "?",
            "citing_subject": (u_subj or "")[:80],
            "cited_subject": (v_subj or "")[:80],
            "excerpt_found": excerpt is not None,
            "excerpt": excerpt or "[not found in citing text]",
        })

    with open(TABLES / "backward_audit_sample.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=audit_rows[0].keys() if audit_rows else
                                       ["citing", "citing_year", "cited",
                                        "cited_year", "year_gap",
                                        "citing_subject", "cited_subject",
                                        "excerpt_found", "excerpt"],
                            delimiter="\t")
        w.writeheader()
        for r in audit_rows:
            w.writerow(r)

    # Print summary
    print("=== Edge orientation (references) ===")
    r = rows_by_label.get("references", {})
    dated = r["forward"] + r["backward"] + r["same"]
    print(f"  forward:      {r['forward']:>6,}  ({r['forward']/dated:.2%})")
    print(f"  backward:     {r['backward']:>6,}  ({r['backward']/dated:.2%})")
    print(f"  same-year:    {r['same']:>6,}  ({r['same']/dated:.2%})")
    print(f"  missing_date: {r['missing_date']:>6,}")
    print()
    print("=== Per-edge-type backward fraction ===")
    for lbl, r in sorted(rows_by_label.items()):
        dated = r["forward"] + r["backward"] + r["same"]
        if dated:
            print(f"  {lbl:15s}  back/dated = {r['backward']/dated:.2%}  "
                  f"(forward={r['forward']:,}, backward={r['backward']:,})")
    print()
    if age_diffs:
        print(f"=== Age distribution (references) ===")
        arr = np.array(age_diffs)
        print(f"  mean:   {arr.mean():.2f} years")
        print(f"  median: {int(np.median(arr))} years")
        print(f"  q25:    {int(np.quantile(arr, 0.25))}")
        print(f"  q75:    {int(np.quantile(arr, 0.75))}")
        print(f"  min:    {arr.min()}")
        print(f"  max:    {arr.max()}")
    print()
    print(f"=== Backward-edge audit sample ===")
    print(f"  Wrote {sample_n} sampled edges to {TABLES / 'backward_audit_sample.tsv'}")
    excerpts_found = sum(1 for r in audit_rows if r["excerpt_found"])
    print(f"  Excerpts located: {excerpts_found}/{sample_n}")
    print()
    if audit_rows:
        print("Top 5 sampled rows (for quick eyeball):")
        for r in audit_rows[:5]:
            print(f"  {r['citing']} ({r['citing_year']}) → {r['cited']} ({r['cited_year']})  "
                  f"gap={r['year_gap']}  found={r['excerpt_found']}")


if __name__ == "__main__":
    main()
