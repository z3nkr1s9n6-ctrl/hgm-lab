# hgm-lab

**A clean-room replication of the Huxley–Gödel Machine ([arXiv:2510.21614](https://arxiv.org/abs/2510.21614)) in a simulated self-improvement environment — plus an estimator-robustness study the original paper doesn't run.**

The Huxley–Gödel Machine (HGM) searches a tree of self-modifying coding agents, guiding expansion by *clade metaproductivity* (CMP) instead of an agent's own benchmark score. Reproducing its SWE-bench experiments costs ~$5,000 in LLM calls. This repo instead builds a fast simulation that reproduces the paper's core phenomenon — the **Metaproductivity–Performance Mismatch** — by construction: with some probability a self-modification is a "benchmark hack" that boosts an agent's score while collapsing its ability to produce good descendants. Policies observe only Bernoulli task outcomes; the simulation's hidden ground truth lets us measure what benchmark experiments cannot — the *true* utility of the agent each search policy returns.

Full write-up with methods and limitations: **[REPORT.md](REPORT.md)**.

## Result 1 — Replication: clade guidance wins, and the gap grows with budget

HGM is implemented per Algorithm 1 of the paper (Thompson sampling over pooled clade counts, τ = B/b scheduler, UCB-Air widening with α = 0.6, pessimistic best-belief final selection), against DGM-like (score-proportional parent choice), SICA-like (greedy best-scorer), and uniform-random baselines. All policies face identically-seeded environments, so comparisons are paired across 40 seeds.

![Final-agent quality vs budget](results/fig1_utility_vs_budget.png)

| policy | b=200 | b=400 | b=800 | b=1600 |
|---|---|---|---|---|
| uniform | 0.480 | 0.502 | 0.554 | 0.603 |
| SICA-like (greedy own-score) | 0.526 | 0.511 | 0.583 | 0.589 |
| DGM-like (score-proportional) | 0.544 | 0.572 | 0.653 | 0.685 |
| **HGM (pooled CMP)** | 0.551 | **0.643** | **0.761** | **0.844** |

At budget 1600, HGM beats the DGM-like baseline by **+0.159 true utility (paired t-test, p = 2.4 × 10⁻⁶)** and the SICA-like baseline by **+0.256 (p = 8.5 × 10⁻¹⁰)**. Greedy own-score search barely beats random at scale — it keeps deepening brittle-hack lineages. The paper's overfitting critique also reproduces: own-score selection routinely returns agents with perfect empirical scores (3/3) but mediocre true utility.

The environment also replicates the mismatch itself. Correlation of each guidance signal with **true metaproductivity** (max descendant utility — ground truth unavailable outside simulation):

| guidance signal | r (true metaproductivity) | r (empirical CMP) |
|---|---|---|
| agent's own score (DGM/SICA-style) | 0.44 | 0.34 |
| pooled clade rate (HGM's CMP̂) | **0.86** | 0.94 |
| shrunk clade-max (ours, below) | 0.85 | **0.96** |

Same qualitative gap as the paper's Table 1 (they report 0.28–0.44 for own-score guidance vs. 0.63–0.78 for HGM).

## Result 2 — Novelty: a *more faithful* CMP estimator does not make a better HGM

CMP is *defined* in the paper as an expected clade **max**, but their estimator is a pooled clade **mean**. Does closing that gap help? We build a one-parameter estimator family: shrink each clade member's Beta posterior toward the pooled clade mean with strength κ (hierarchical Beta–Binomial), then take the **max of member-level Thompson draws** as the expansion score. κ → ∞ recovers the paper's pooled mean; small κ is the definition-faithful max. We also test depth-weighted pooling (γ^depth weights; γ > 1 up-weights deep descendants).

![Estimator study](results/fig3_estimator_study.png)

| estimator (budget 1600) | mean utility | vs. pooled (paired) |
|---|---|---|
| clade-max, κ=4 (faithful to definition) | 0.761 | **−0.084, p = 0.0001** |
| clade-max, κ=16 | 0.807 | n.s. |
| clade-max, κ=64 | 0.858 | +0.016, p = 0.35 |
| **pooled mean (paper)** | 0.842 | — |
| depth-weighted, γ=1.3 / 1.6 / 2.0 | 0.838 / 0.849 / 0.820 | all n.s. |

Three findings:

1. **No estimator variant significantly beats the pooled mean** — in the standard environment or in a high-mismatch variant (p_brittle = 0.45, 60 seeds, p = 0.78).
2. **Weak shrinkage actively hurts** (κ=4: p = 0.0001). An optimistic max over noisy member posteriors concentrates expansion on the currently-best clade, destroying the implicit exploration that evaluation-count-weighted pooling provides for free: small fresh clades keep wide posteriors and keep winning occasional Thompson draws.
3. **The dissociation.** The κ=4 max estimator has the *highest* correlation with empirical CMP (r = 0.96, vs. 0.94 for pooled) yet is the *worst* search guide in the family. **Correlation with empirical CMP — the validation metric used in the paper's Table 1 — does not predict end-to-end search performance.**

Practical takeaway: HGM's advantage comes from *clade-level evidence pooling* and *decoupled evaluation*, not from the fidelity of its CMP estimate. Headroom lies in evaluation allocation and widening schedules, not sharper estimators — and estimator-target correlation should not be used as a proxy for search quality.

## Quickstart

```bash
pip install -r requirements.txt
python -m hgm_lab.run --budgets 200 400 800 1600 --seeds 40 --out results
python -m hgm_lab.plots results        # fig1, fig2, summary.csv
python -m hgm_lab.sweep --budgets 1600 --seeds 60 \
    --configs pooled max:4 max:64 gamma:1.6 --out results/sweep.csv
python -m hgm_lab.analysis results     # fig3
```

Runs in minutes on a laptop. Dependencies: numpy, scipy, matplotlib. No API keys, no GPUs.

## Layout

```
hgm_lab/
  env.py        simulated self-improvement tree (latent utility + meta-skill,
                "benchmark hack" modifications create the mismatch)
  policies.py   HGM (Algorithm 1), estimator variants, DGM/SICA-like baselines
  run.py        main comparison + estimator-correlation analysis
  sweep.py      hyperparameter sweeps (shrinkage kappa, depth-weight gamma)
  plots.py      figures 1-2
  analysis.py   figure 3 (estimator study)
results/        CSVs + figures from the runs reported in REPORT.md
```

## Relation to the original work

This is an independent, unofficial study. The environment, code, and analysis are original; the HGM algorithm, CMP concept, and baselines follow the descriptions in [Wang et al., 2025](https://arxiv.org/abs/2510.21614) (official code: [metauto-ai/HGM](https://github.com/metauto-ai/HGM)). Nothing here evaluates real coding agents; simulation-only caveats are in [REPORT.md](REPORT.md) §6.

## License

MIT
