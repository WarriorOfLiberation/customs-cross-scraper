"""Q2: Token-overlap between query rulings and the gold HTSUS leaf string.

If lexical overlap is low (median < 1 content-token) the BM25-leaf baseline is
informationally starved — there's no overlap signal to score on. Motivates
graph-aware methods that don't rely on direct token matching.

Output:
  parallel-track-HPN/outputs/figures/leaf_lexical_overlap.{pdf,png}
  parallel-track-HPN/outputs/tables/leaf_lexical_overlap.csv
"""
from __future__ import annotations

import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent.parent / "parallel-track" / "retrievers"))

from data import load_hpn_data  # noqa: E402
from bm25 import tokenize  # noqa: E402  parallel-track tokenizer (lower, dedup, stopword)

OUT_FIG = _HERE.parent / "outputs" / "figures"
OUT_TBL = _HERE.parent / "outputs" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TBL.mkdir(parents=True, exist_ok=True)


def main():
    data = load_hpn_data()
    overlaps_leaf = []
    overlaps_notes = []
    for q in data.queries:
        gold = data.gold_leaf[q]
        qtoks = set(tokenize(data.split.query_text[q]))
        leaf_toks = set(tokenize(data.leaf_text.get(gold, "")))
        notes_toks = set(tokenize(data.leaf_notes_text.get(gold, "")))
        overlaps_leaf.append(len(qtoks & leaf_toks))
        overlaps_notes.append(len(qtoks & notes_toks))

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    bins = np.arange(0, max(max(overlaps_leaf), max(overlaps_notes)) + 2)
    ax.hist(overlaps_leaf, bins=bins, alpha=0.65, label="leaf description only", color="C0",
            edgecolor="black")
    ax.hist(overlaps_notes, bins=bins, alpha=0.65, label="leaf + breadcrumb notes",
            color="C2", edgecolor="black")
    ax.set_xlabel("token-set overlap (query, gold leaf text)")
    ax.set_ylabel("number of queries")
    ax.legend(framealpha=0.92)
    ax.set_title("Vocabulary overlap between query and gold HTSUS leaf")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "leaf_lexical_overlap.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIG / "leaf_lexical_overlap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    with (OUT_TBL / "leaf_lexical_overlap.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["field", "median", "mean", "pct_zero_overlap"])
        for label, arr in [("leaf", overlaps_leaf), ("notes", overlaps_notes)]:
            zero = sum(1 for x in arr if x == 0) / len(arr)
            w.writerow([label, statistics.median(arr), f"{statistics.mean(arr):.2f}",
                        f"{100*zero:.1f}"])

    print(f"queries: {len(data.queries):,}")
    print(f"leaf overlap   : median={statistics.median(overlaps_leaf)}, "
          f"mean={statistics.mean(overlaps_leaf):.2f}, "
          f"zero={100*sum(1 for x in overlaps_leaf if x == 0)/len(overlaps_leaf):.1f}%")
    print(f"notes overlap  : median={statistics.median(overlaps_notes)}, "
          f"mean={statistics.mean(overlaps_notes):.2f}, "
          f"zero={100*sum(1 for x in overlaps_notes if x == 0)/len(overlaps_notes):.1f}%")
    print(f"wrote {OUT_FIG}/leaf_lexical_overlap.{{pdf,png}}")
    print(f"wrote {OUT_TBL}/leaf_lexical_overlap.csv")


if __name__ == "__main__":
    main()
