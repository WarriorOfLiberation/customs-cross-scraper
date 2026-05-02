"""Q2: Degree distribution + heavy-tail fit.

The early stat showed 97% of cited rulings have ≤5 citers, 0.7% are hubs (≥11).
We want to know:
  - Is the in-degree distribution a power-law or lognormal? Both fit "heavy-tail."
  - Do `references` vs `revokes` vs `modifies` edges have different degree shapes?
  - Out-degree shape — how many citations does a typical ruling make?
  - Stratified: does HQ have different in-degree shape than NY?

Output:
  outputs/tables/degree_summary.csv
  outputs/tables/degree_fits.csv          powerlaw vs lognormal vs stretched-exp LR
  outputs/figures/degree_loglog.pdf       in-degree CCDF, with fit overlays
  outputs/figures/degree_by_type.pdf      in-degree CCDF stratified by ruling type
"""
from __future__ import annotations

import csv
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import powerlaw

from analysis.load import OUTPUTS, load_graph, references_only

TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"

# powerlaw spams over its own warnings; suppress for clean output
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*divide by zero.*")
warnings.filterwarnings("ignore", message=".*invalid value.*")


def fit_summary(values: list[int]) -> dict:
    """Run powerlaw, lognormal, exponential fits; return parameters and LR tests.

    Returns NaN/None for fits that fail (e.g., too few unique values, monotone tail).
    """
    arr = np.array([v for v in values if v > 0], dtype=float)
    if len(arr) < 30 or len(np.unique(arr)) < 4:
        return {"n": int(len(arr)), "note": "too few unique values"}
    try:
        fit = powerlaw.Fit(arr, discrete=True, verbose=False)
    except Exception as e:
        return {"n": int(len(arr)), "note": f"fit_failed: {e}"}

    def _safe(label, alt):
        try:
            R, p = fit.distribution_compare(label, alt, normalized_ratio=True)
            return round(R, 3), round(p, 4)
        except Exception:
            return None, None

    R_pl_ln, p_pl_ln = _safe("power_law", "lognormal")
    R_pl_exp, p_pl_exp = _safe("power_law", "exponential")
    R_pl_strexp, p_pl_strexp = _safe("power_law", "stretched_exponential")

    def _round(v, nd=3):
        try:
            return round(float(v), nd)
        except Exception:
            return None

    return {
        "n": int(len(arr)),
        "x_min": int(fit.power_law.xmin) if fit.power_law.xmin else None,
        "alpha": _round(fit.power_law.alpha),
        "sigma": _round(fit.power_law.sigma),
        "ln_mu": _round(fit.lognormal.mu),
        "ln_sigma": _round(fit.lognormal.sigma),
        "R(pl_vs_ln)": R_pl_ln,
        "p(pl_vs_ln)": p_pl_ln,
        "R(pl_vs_exp)": R_pl_exp,
        "p(pl_vs_exp)": p_pl_exp,
        "R(pl_vs_strexp)": R_pl_strexp,
        "p(pl_vs_strexp)": p_pl_strexp,
    }


def ccdf(values: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Empirical complementary CDF for log-log plotting."""
    arr = np.array(sorted([v for v in values if v > 0]))
    if not len(arr):
        return np.array([]), np.array([])
    n = len(arr)
    # P(X >= x) for each unique x
    uniq, counts = np.unique(arr, return_counts=True)
    cum = np.cumsum(counts)
    ccdf_vals = 1.0 - (cum - counts) / n  # at x_i, count at-or-above
    return uniq, ccdf_vals


def main() -> None:
    G_multi = load_graph()
    G_ref = references_only(G_multi)

    # All-references in/out
    in_deg = [d for _, d in G_ref.in_degree()]
    out_deg = [d for _, d in G_ref.out_degree()]

    # Per edge-label in-degree
    by_label: dict[str, dict[str, int]] = {}
    for u, v, d in G_multi.edges(data=True):
        lbl = d["edge_label"]
        by_label.setdefault(lbl, Counter())[v] += 1

    summary_rows = []
    summary_rows.append({
        "subset": "references_in",
        "n_total_nodes": len(in_deg),
        "n_with_deg": sum(1 for d in in_deg if d > 0),
        "max": max(in_deg),
        "mean": round(np.mean(in_deg), 3),
        "median": int(np.median(in_deg)),
        "p90": int(np.quantile(in_deg, 0.9)),
        "p99": int(np.quantile(in_deg, 0.99)),
    })
    summary_rows.append({
        "subset": "references_out",
        "n_total_nodes": len(out_deg),
        "n_with_deg": sum(1 for d in out_deg if d > 0),
        "max": max(out_deg),
        "mean": round(np.mean(out_deg), 3),
        "median": int(np.median(out_deg)),
        "p90": int(np.quantile(out_deg, 0.9)),
        "p99": int(np.quantile(out_deg, 0.99)),
    })
    for lbl, counter in by_label.items():
        vals = list(counter.values())
        if not vals:
            continue
        summary_rows.append({
            "subset": f"{lbl}_in",
            "n_total_nodes": len(vals),
            "n_with_deg": sum(1 for d in vals if d > 0),
            "max": max(vals),
            "mean": round(np.mean(vals), 3),
            "median": int(np.median(vals)),
            "p90": int(np.quantile(vals, 0.9)),
            "p99": int(np.quantile(vals, 0.99)),
        })

    with open(TABLES / "degree_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        w.writeheader()
        w.writerows(summary_rows)

    # Distribution fits — only on nodes that have at least one citation
    fit_rows = []
    fit_rows.append({"subset": "references_in", **fit_summary(in_deg)})
    fit_rows.append({"subset": "references_out", **fit_summary(out_deg)})
    for lbl, counter in by_label.items():
        fit_rows.append({"subset": f"{lbl}_in", **fit_summary(list(counter.values()))})

    # Pad missing keys
    all_keys = set()
    for r in fit_rows:
        all_keys.update(r.keys())
    for r in fit_rows:
        for k in all_keys:
            r.setdefault(k, "")

    cols = ["subset", "n", "x_min", "alpha", "sigma", "ln_mu", "ln_sigma",
            "R(pl_vs_ln)", "p(pl_vs_ln)", "R(pl_vs_exp)", "p(pl_vs_exp)",
            "R(pl_vs_strexp)", "p(pl_vs_strexp)", "note"]
    with open(TABLES / "degree_fits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in fit_rows:
            w.writerow({k: r.get(k, "") for k in cols})

    # Plot: in-degree CCDF for references-only with power-law overlay
    arr_in = np.array([d for d in in_deg if d > 0], dtype=float)
    fit = powerlaw.Fit(arr_in, discrete=True, verbose=False)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    fit.plot_ccdf(color="steelblue", linewidth=2, ax=ax,
                  label=f"observed (n={len(arr_in):,})")
    fit.power_law.plot_ccdf(color="crimson", linestyle="--", ax=ax,
                            label=f"power-law fit α={fit.power_law.alpha:.2f}, "
                                  f"x_min={fit.power_law.xmin:.0f}")
    fit.lognormal.plot_ccdf(color="darkgreen", linestyle=":", ax=ax,
                            label=f"lognormal fit μ={fit.lognormal.mu:.2f}, "
                                  f"σ={fit.lognormal.sigma:.2f}")
    ax.set_xlabel("In-degree (citations received)")
    ax.set_ylabel("P(K ≥ k)")
    ax.set_title("CROSS precedent graph — in-degree CCDF (references)")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES / "degree_loglog.pdf")
    plt.savefig(FIGURES / "degree_loglog.png", dpi=150)
    plt.close()

    # Plot: stratified by ruling type
    fig, ax = plt.subplots(figsize=(6, 4.5))
    palette = {"HQ": "crimson", "NY": "steelblue", "LEGACY": "goldenrod",
               "DD": "darkgreen", "HRL": "purple", "NY_G": "gray", "OTHER": "lightgray"}
    for rtype in ["HQ", "NY", "LEGACY"]:
        # In-degree restricted to nodes of this type
        deg_by_type = []
        for n, d in G_ref.in_degree():
            if G_ref.nodes[n].get("ruling_type") == rtype and d > 0:
                deg_by_type.append(d)
        if len(deg_by_type) < 30:
            continue
        x, y = ccdf(deg_by_type)
        ax.loglog(x, y, marker="o", linestyle="-", markersize=3,
                  alpha=0.6, color=palette.get(rtype, "gray"),
                  label=f"{rtype} (n={len(deg_by_type):,})")
    ax.set_xlabel("In-degree (citations received)")
    ax.set_ylabel("P(K ≥ k)")
    ax.set_title("In-degree CCDF stratified by ruling type")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES / "degree_by_type.pdf")
    plt.savefig(FIGURES / "degree_by_type.png", dpi=150)
    plt.close()

    print("=== Degree summary ===")
    for r in summary_rows:
        print(f"  {r['subset']:20s}  n_with_deg={r['n_with_deg']:>5,}  "
              f"max={r['max']:>4d}  mean={r['mean']:>5.2f}  p99={r['p99']}")
    print()
    print("=== Distribution fits (references_in) ===")
    pl_in = next(r for r in fit_rows if r["subset"] == "references_in")
    for k, v in pl_in.items():
        print(f"  {k}: {v}")
    print()
    print("Interpretation: R > 0 with p < 0.05 → power-law preferred over alternative;")
    print("                R < 0 with p < 0.05 → alternative preferred over power-law.")


if __name__ == "__main__":
    main()
