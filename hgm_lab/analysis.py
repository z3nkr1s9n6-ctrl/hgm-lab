"""Fig 3: the estimator-fidelity study at budget 1600."""

import csv
import numpy as np
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(d="results"):
    d = Path(d)
    runs = defaultdict(dict)
    for r in csv.DictReader(open(d / "results.csv")):
        if int(r["budget"]) == 1600:
            runs[r["policy"]][int(r["seed"])] = float(r["final_true_u"])
    for r in csv.DictReader(open(d / "sweep.csv")):
        if int(r["budget"]) == 1600 and r["config"] != "own_score_note":
            runs["sweep_" + r["config"]][int(r["seed"])] = float(r["final_true_u"])

    order = [
        ("hgm_max",         "max, $\\kappa{=}4$\n(faithful to def.)"),
        ("sweep_max:16",    "max, $\\kappa{=}16$"),
        ("sweep_max:64",    "max, $\\kappa{=}64$"),
        ("hgm",             "pooled mean\n(paper)"),
        ("sweep_gamma:1.3", "depth-wt $\\gamma{=}1.3$"),
        ("sweep_gamma:1.6", "depth-wt $\\gamma{=}1.6$"),
        ("sweep_gamma:2.0", "depth-wt $\\gamma{=}2.0$"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs, mus, ses, labels = [], [], [], []
    for i, (k, lab) in enumerate(order):
        if k not in runs:
            continue
        v = np.array(list(runs[k].values()))
        xs.append(i); mus.append(v.mean()); ses.append(v.std() / len(v) ** 0.5)
        labels.append(lab + f"\n(n={len(v)})")
    colors = ["#c44e52", "#dd8452", "#ccb974", "#4c72b0", "#8172b2", "#937860", "#64b5cd"]
    ax.bar(range(len(xs)), mus, yerr=ses, capsize=4, color=colors[:len(xs)], alpha=0.85)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.6, 0.95)
    ax.set_ylabel("True utility of returned agent")
    ax.set_title("CMP estimator variants, budget = 1600 (mean $\\pm$ s.e.)\n"
                 "Max-fidelity does not help; weak shrinkage hurts", fontsize=11)
    ax.axhline(np.mean(list(runs["hgm"].values())), ls="--", c="#4c72b0", alpha=0.5)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(d / "fig3_estimator_study.png", dpi=160)
    print("wrote", d / "fig3_estimator_study.png")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
