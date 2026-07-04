"""Experiment runner.

Usage:
    python -m hgm_lab.run --budgets 200 400 800 1600 --seeds 40
Writes results/results.csv (one row per run) and
results/correlations.csv (estimator-quality analysis on HGM trees).
"""

from __future__ import annotations

import argparse
import csv
import numpy as np
from pathlib import Path
from scipy import stats

from .env import SelfImprovementEnv, EnvConfig
from .policies import POLICIES, PolicyConfig


# ------------------------------------------------- estimator-quality analysis
def estimator_predictions(env):
    """For every node with >=1 evaluated strict descendant, return
    (own_score, pooled_cmp, max_cmp, true_mp, empirical_cmp).

    own_score     : node's empirical mean            (DGM/SICA-style guidance)
    pooled_cmp    : clade success rate, node itself excluded  (paper's CMP-hat,
                    leave-self-out to avoid trivial leakage)
    max_cmp       : our estimator - expected clade max under shrunk
                    Beta posteriors (Monte-Carlo, node itself excluded)
    true_mp       : max TRUE utility among strict descendants (simulation
                    ground truth for metaproductivity)
    empirical_cmp : paper's Appendix-D target (max empirical mean in clade,
                    root excluded)
    """
    rng = np.random.default_rng(0)
    rows = []
    kappa = 4.0
    for a in env.agents:
        desc = [i for i in env.clade(a.idx) if i != a.idx]
        if not desc:
            continue
        evaluated = [i for i in desc if env.agents[i].n_evals > 0]
        if not evaluated:
            continue
        ns = sum(env.agents[i].n_success for i in desc)
        nf = sum(env.agents[i].n_failure for i in desc)
        pooled = (1 + ns) / (2 + ns + nf)
        m_c = pooled
        draws = np.zeros((256, len(desc)))
        for k, i in enumerate(desc):
            ai = env.agents[i]
            draws[:, k] = rng.beta(kappa * m_c + ai.n_success,
                                   kappa * (1 - m_c) + ai.n_failure, size=256)
        max_cmp = float(draws.max(axis=1).mean())
        true_mp = max(env.agents[i].u for i in desc)
        emp = env.empirical_cmp(a.idx)
        rows.append((a.empirical_mean if a.n_evals else np.nan,
                     pooled, max_cmp, true_mp, emp, a.n_evals))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="+", default=[200, 400, 800, 1600])
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mode = "a" if args.append else "w"
    res_f = open(out / "results.csv", mode, newline="")
    res = csv.writer(res_f)
    if not args.append:
        res.writerow(["policy", "budget", "seed", "final_true_u", "final_emp_u",
                      "tree_size", "best_true_u_in_tree"])

    corr_rows = []

    for budget in args.budgets:
        for seed in range(args.seed_start, args.seed_start + args.seeds):
            for name in args.policies:
                rng = np.random.default_rng(10_000 * budget + 100 * seed + hash(name) % 97)
                env = SelfImprovementEnv(EnvConfig(), np.random.default_rng(
                    777_000 + 1000 * budget + seed))  # same env dynamics per (budget, seed)
                cfg = PolicyConfig(budget=budget)
                final = POLICIES[name](env, cfg, rng)
                a = env.agents[final]
                res.writerow([name, budget, seed,
                              f"{env.true_utility(final):.4f}",
                              f"{a.empirical_mean:.4f}",
                              len(env.agents),
                              f"{max(x.u for x in env.agents):.4f}"])
                if name == "hgm" and budget == max(args.budgets):
                    corr_rows.extend(estimator_predictions(env))
        print(f"budget {budget} done", flush=True)
    res_f.close()

    # correlations of each guidance signal against ground-truth metaproductivity
    with open(out / ("correlations_%d.csv" % args.seed_start), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["estimator", "target", "pearson", "n"])
        arr = np.array([r[:5] for r in corr_rows], dtype=float)
        names = ["own_score", "pooled_cmp", "max_cmp"]
        for tgt_idx, tgt in [(3, "true_metaproductivity"), (4, "empirical_cmp")]:
            for est_idx, est in enumerate(names):
                mask = ~np.isnan(arr[:, est_idx]) & ~np.isnan(arr[:, tgt_idx])
                if mask.sum() > 2:
                    r, _ = stats.pearsonr(arr[mask, est_idx], arr[mask, tgt_idx])
                    w.writerow([est, tgt, f"{r:.4f}", int(mask.sum())])
    print("wrote", out / "results.csv", "and", out / "correlations.csv")


if __name__ == "__main__":
    main()
