"""Aggregate HPN run outputs into leaderboard CSVs and per-level plots.

Reads outputs/results/*.summary.json (overall) and outputs/results/*.jsonl
(per-query, for stratification + significance) and writes:

  outputs/tables/leaderboard.csv       — overall per-level R@K + MRR per retriever
  outputs/figures/recall_at_k.pdf+png  — 4-panel R@K plot (H4, H6, H8, all)

Usage:
    uv run python parallel-track-HPN/compare.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from eval import KS  # noqa: E402

RESULTS_DIR = _HERE / "outputs" / "results"
TABLES_DIR = _HERE / "outputs" / "tables"
FIGURES_DIR = _HERE / "outputs" / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Order on the leaderboard / plots
RETRIEVER_ORDER = (
    "bm25_leaf", "bm25_notes",
    "dense_leaf", "dense_notes",
    "hpn_ppr", "hpn_ppr_leaky",
)


def _retriever_sort_key(name: str) -> tuple[int, str]:
    if name in RETRIEVER_ORDER:
        return (RETRIEVER_ORDER.index(name), name)
    return (len(RETRIEVER_ORDER), name)


def load_summaries() -> list[dict]:
    """Load all *.summary.json that look like full-set runs (no _nNNN suffix)."""
    out = []
    for p in sorted(RESULTS_DIR.glob("*.summary.json")):
        # Skip smoke-limited runs (their stems contain _nNNN)
        stem = p.name[:-len(".summary.json")]
        if "_n" in stem and stem.rsplit("_n", 1)[-1].isdigit():
            continue
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        out.append(data)
    out.sort(key=lambda d: _retriever_sort_key(d.get("retriever", "")))
    return out


def write_leaderboard(summaries: list[dict]) -> Path:
    out = TABLES_DIR / "leaderboard.csv"
    levels = ("H4", "H6", "H8")
    fieldnames = ["retriever", "n_queries"]
    for lvl in levels:
        for k in KS:
            fieldnames.append(f"{lvl}_R@{k}")
        fieldnames.append(f"{lvl}_MRR")

    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for s in summaries:
            row = {"retriever": s.get("retriever", "?"),
                   "n_queries": s.get("n_queries", 0)}
            for lvl in levels:
                d = s.get(lvl, {})
                for k in KS:
                    v = d.get(f"R@{k}")
                    row[f"{lvl}_R@{k}"] = f"{v:.4f}" if v is not None else ""
                v = d.get("MRR")
                row[f"{lvl}_MRR"] = f"{v:.4f}" if v is not None else ""
            w.writerow(row)
    return out


def plot_recall_at_k(summaries: list[dict]) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = (("H4", "H4 (heading)"), ("H6", "H6 (subheading)"),
              ("H8", "H8 (legal classification)"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    for ax, (lvl, lvl_label) in zip(axes, levels):
        for s in summaries:
            ks = list(KS)
            ys = [s[lvl][f"R@{k}"] for k in ks]
            label = s["retriever"]
            style = {"hpn_ppr": dict(color="C3", lw=2.0),
                      "hpn_ppr_leaky": dict(color="C3", lw=1.0, linestyle=":"),
                      "bm25_notes": dict(color="C0", lw=1.6),
                      "bm25_leaf": dict(color="C0", lw=1.0, linestyle="--"),
                      "dense_notes": dict(color="C2", lw=1.6),
                      "dense_leaf": dict(color="C2", lw=1.0, linestyle="--")}.get(label, {})
            ax.plot(ks, ys, marker="o", markersize=3, label=label, **style)
        ax.set_xscale("log")
        ax.set_xticks(KS)
        ax.set_xticklabels([str(k) for k in KS])
        ax.set_xlabel("K")
        ax.set_title(lvl_label)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("Recall@K (any leaf at level matches gold prefix)")
    axes[-1].legend(loc="lower right", fontsize=8, framealpha=0.92)
    fig.suptitle("HTSUS leaf retrieval — per-level Recall@K", y=1.02)
    fig.tight_layout()

    out_pdf = FIGURES_DIR / "recall_at_k.pdf"
    out_png = FIGURES_DIR / "recall_at_k.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=160)
    plt.close(fig)
    return out_pdf, out_png


def main():
    summaries = load_summaries()
    if not summaries:
        print("No full-set summary.json files found under outputs/results/.")
        return
    csv_path = write_leaderboard(summaries)
    pdf, png = plot_recall_at_k(summaries)
    print(f"wrote {csv_path}")
    print(f"wrote {pdf}")
    print(f"wrote {png}")
    # Pretty-print the headline H8 R@10
    print("\n--- H8 R@10 ---")
    for s in summaries:
        print(f"  {s.get('retriever','?'):<20} "
              f"R@1={s['H8']['R@1']:.3f}  "
              f"R@10={s['H8']['R@10']:.3f}  "
              f"R@100={s['H8']['R@100']:.3f}  "
              f"MRR={s['H8']['MRR']:.3f}")


if __name__ == "__main__":
    main()
