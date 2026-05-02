"""Compare retriever runs and produce a leaderboard CSV + Recall@K plot.

Reads parallel-track/outputs/results/*.summary.json, builds a table.

Usage:
    uv run python parallel-track/compare.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

OUTPUTS = _HERE / "outputs"
RESULTS = OUTPUTS / "results"
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def main():
    summaries = []
    for p in sorted(RESULTS.glob("*.summary.json")):
        summaries.append(json.loads(p.read_text()))
    if not summaries:
        print(f"No summaries found in {RESULTS}. Run `parallel-track/run.py` first.")
        sys.exit(1)

    # ----- Leaderboard CSV -----
    rows = []
    metric_keys = ["recall@5", "recall@10", "recall@20", "recall@50",
                    "mrr", "ndcg@10"]
    for s in summaries:
        for subset in ("overall", "doctrinal", "vanilla"):
            sd = s.get(subset, {})
            if not sd or sd.get("n_queries", 0) == 0:
                continue
            row = {"retriever": s["retriever"], "subset": subset,
                   "n_queries": int(sd["n_queries"])}
            for m in metric_keys:
                row[m] = round(sd.get(m, 0.0), 4)
            rows.append(row)

    leaderboard_path = TABLES / "leaderboard.csv"
    with open(leaderboard_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {leaderboard_path}")

    # ----- Doctrinal vs vanilla *gap* — the headline NLP finding -----
    gap_rows = []
    for s in summaries:
        doc = s.get("doctrinal", {})
        van = s.get("vanilla", {})
        if not (doc and van):
            continue
        if doc.get("n_queries", 0) == 0 or van.get("n_queries", 0) == 0:
            continue
        gap_rows.append({
            "retriever": s["retriever"],
            "doctrinal_R@10": round(doc["recall@10"], 4),
            "vanilla_R@10": round(van["recall@10"], 4),
            "gap_R@10": round(doc["recall@10"] - van["recall@10"], 4),
            "doctrinal_R@20": round(doc["recall@20"], 4),
            "vanilla_R@20": round(van["recall@20"], 4),
            "gap_R@20": round(doc["recall@20"] - van["recall@20"], 4),
        })
    if gap_rows:
        gap_path = TABLES / "doctrinal_vs_vanilla_gap.csv"
        with open(gap_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=gap_rows[0].keys())
            w.writeheader()
            w.writerows(gap_rows)
        print(f"Wrote {gap_path}")

    # ----- Recall@K curves -----
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, subset, title in zip(axes, ["overall", "doctrinal", "vanilla"],
                                   ["All queries", "Doctrinal subset", "Vanilla subset"]):
        for s in summaries:
            sd = s.get(subset, {})
            if not sd or sd.get("n_queries", 0) == 0:
                continue
            ks = [5, 10, 20, 50]
            vals = [sd.get(f"recall@{k}", 0.0) for k in ks]
            ax.plot(ks, vals, marker="o", label=s["retriever"])
        ax.set_xlabel("K")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 50])
        ax.set_xticklabels(["5", "10", "20", "50"])
        if subset == "overall":
            ax.set_ylabel("Recall@K")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES / "recall_at_k.pdf")
    plt.savefig(FIGURES / "recall_at_k.png", dpi=150)
    plt.close()
    print(f"Wrote {FIGURES / 'recall_at_k.png'}")

    # ----- ASCII print-out -----
    print("\n=== Leaderboard ===")
    cols = ["retriever", "subset", "n", "R@5", "R@10", "R@20", "R@50", "MRR", "nDCG@10"]
    print("  " + "  ".join(f"{c:<14}" for c in cols))
    print("  " + "  ".join("-" * 14 for _ in cols))
    # Sort: by retriever name, then subset (overall, doctrinal, vanilla)
    subset_order = {"overall": 0, "doctrinal": 1, "vanilla": 2}
    rows_sorted = sorted(rows, key=lambda r: (r["retriever"], subset_order.get(r["subset"], 99)))
    for r in rows_sorted:
        vals = [r["retriever"], r["subset"], str(r["n_queries"]),
                f"{r['recall@5']:.3f}", f"{r['recall@10']:.3f}",
                f"{r['recall@20']:.3f}", f"{r['recall@50']:.3f}",
                f"{r['mrr']:.3f}", f"{r['ndcg@10']:.3f}"]
        print("  " + "  ".join(f"{v:<14}" for v in vals))

    if gap_rows:
        print("\n=== Doctrinal − Vanilla gap (positive = retriever helps doctrinal more) ===")
        for r in gap_rows:
            print(f"  {r['retriever']:<14}  doctrinal R@10={r['doctrinal_R@10']:.3f}  "
                  f"vanilla R@10={r['vanilla_R@10']:.3f}  "
                  f"gap={r['gap_R@10']:+.3f}")


if __name__ == "__main__":
    main()
