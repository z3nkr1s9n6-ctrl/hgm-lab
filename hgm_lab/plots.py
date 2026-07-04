"""Generate figures from results/results.csv."""

import csv
import numpy as np
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "hgm": "HGM (paper)",
    "hgm_max": "HGM clade-max $\\kappa{=}4$ (variant)",
    "hgm_gamma": "HGM-$\\gamma$ (ablation)",
    "dgm_like": "DGM-like",
    "sica_like": "SICA-like",
    "uniform": "Uniform",
}
ORDER = ["uniform", "sica_like", "dgm_like", "hgm", "hgm_max"]
COLORS = {"hgm": "#4c72b0", "hgm_max": "#c44e52", "hgm_gamma": "#8172b2",
          "dgm_like": "#55a868", "sica_like": "#ccb974", "uniform": "#8c8c8c"}


def load(path):
    data = defaultdict(lambda: defaultdict(list))  # policy -> budget -> [u]
    with open(path) as f:
        for row in csv.DictReader(f):
            data[row["policy"]][int(row["budget"])].append(float(row["final_true_u"]))
    return data


def main(results_dir="results"):
    d = Path(results_dir)
    data = load(d / "results.csv")
    budgets = sorted(next(iter(data.values())).keys())

    # ---- Fig 1: final true utility vs budget (mean +/- s.e.)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for p in ORDER:
        if p not in data:
            continue
        mu = [np.mean(data[p][b]) for b in budgets]
        se = [np.std(data[p][b]) / np.sqrt(len(data[p][b])) for b in budgets]
        ax.errorbar(budgets, mu, yerr=se, marker="o", capsize=3,
                    label=LABELS[p], color=COLORS[p],
                    lw=2.2 if p == "hgm_max" else 1.4)
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Budget (expansions + single-task evaluations)")
    ax.set_ylabel("True utility of returned agent")
    ax.set_title("Final-agent quality vs. search budget (mean $\\pm$ s.e., 40 seeds)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(d / "fig1_utility_vs_budget.png", dpi=160)

    # ---- Fig 2: distribution at max budget
    bmax = budgets[-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [data[p][bmax] for p in ORDER if p in data]
    labels = [LABELS[p] for p in ORDER if p in data]
    colors = [COLORS[p] for p in ORDER if p in data]
    parts = ax.violinplot(xs, showmeans=True)
    for body, c in zip(parts["bodies"], colors):
        body.set_facecolor(c)
        body.set_alpha(0.6)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("True utility of returned agent")
    ax.set_title(f"Returned-agent utility distribution, budget={bmax} (40 seeds)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(d / "fig2_distribution.png", dpi=160)

    # ---- summary table
    with open(d / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy"] + [f"budget_{b}" for b in budgets])
        for p in ORDER:
            if p in data:
                w.writerow([p] + [f"{np.mean(data[p][b]):.4f}+-{np.std(data[p][b])/np.sqrt(len(data[p][b])):.4f}"
                                  for b in budgets])
    print("figures + summary written to", d)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
