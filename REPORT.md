# Does a Better CMP Estimator Make a Better Huxley–Gödel Machine?

**A clean-room replication and estimator-robustness study of arXiv:2510.21614 in a simulated self-improvement environment.**

## 1. Background

The Huxley–Gödel Machine (HGM; Wang et al., 2025, [arXiv:2510.21614](https://arxiv.org/abs/2510.21614)) frames self-improving coding-agent development as tree search: nodes are agents, an *expansion* asks an agent to self-modify (producing a child), and an *evaluation* runs one agent on one benchmark task. The paper's central observation is the **Metaproductivity–Performance Mismatch (MPM)**: an agent's own benchmark score is a weak predictor of the long-term potential of its descendants. Prior systems (Darwin Gödel Machine, SICA) expand high-scoring agents; HGM instead scores each agent by its **clade metaproductivity (CMP)** — defined as the *expected maximum utility over the agent's eventual clade* — and selects parents via Thompson sampling over a CMP estimate.

The paper's estimator, however, is not a max. It is the **pooled success rate of the clade**:

CMP̂(a) = n<sup>C</sup><sub>succ</sub>(a) / (n<sup>C</sup><sub>succ</sub>(a) + n<sup>C</sup><sub>fail</sub>(a)),

a clade *mean*, weighted by evaluation counts. The paper justifies this estimator by showing it correlates better with empirical CMP than the baselines' own-score guidance (their Table 1). This raises a natural question that the paper does not test:

> **If we estimate CMP more faithfully to its definition (a clade max), does HGM search better?**

This repository answers that question. Because reproducing the paper's SWE-bench experiments costs thousands of dollars in LLM calls, we build a simulation environment that reproduces the MPM by construction, replicate HGM's qualitative claims inside it, and then run a controlled estimator study that would be prohibitively expensive to run with real LLMs.

## 2. Simulated self-improvement environment

Each agent carries two hidden scalars: utility *u* (probability of solving a random task) and meta-skill *s* (quality of its self-modifications). A child's utility drifts upward in expectation iff its parent's meta-skill is high; meta-skill itself drifts randomly. With probability `p_brittle = 0.25`, a modification is a **benchmark hack**: utility jumps (+0.10) while meta-skill collapses (−0.30). This decoupling of score from self-improvement ability generates the MPM endogenously — high scorers are disproportionately likely to be brittle hacks that seed stagnant lineages.

Policies observe only Bernoulli(u) evaluation outcomes, never (u, s). Every expansion or single-task evaluation costs one budget unit, matching the paper's accounting. All policies within a (budget, seed) cell face an identically-seeded environment, so all comparisons below are **paired across seeds**.

The environment validates itself: an agent's own empirical score correlates with true metaproductivity (max descendant utility) at only **r = 0.44**, while clade-pooled estimates reach **r = 0.86** — the same qualitative gap as the paper's Table 1 (own-score guidance 0.28–0.44 vs. HGM 0.63–0.78).

## 3. Replication: clade guidance wins, decisively

We implement HGM per Algorithm 1 of the paper (UCB-Air widening with α = 0.6, Thompson sampling over clade counts, scheduler τ = B/b, best-belief final selection), alongside DGM-like and SICA-like baselines and a uniform-random floor. 40 seeds per budget; the metric is the **true utility of the returned agent** — observable only because this is a simulation.

| policy | b=200 | b=400 | b=800 | b=1600 |
|---|---|---|---|---|
| uniform | 0.480 | 0.502 | 0.554 | 0.603 |
| SICA-like (greedy own-score) | 0.526 | 0.511 | 0.583 | 0.589 |
| DGM-like (score-proportional) | 0.544 | 0.572 | 0.653 | 0.685 |
| **HGM (pooled CMP)** | 0.551 | **0.643** | **0.761** | **0.844** |

HGM's advantage over the DGM-like baseline grows with budget and is highly significant at scale (paired t-test at b=1600: Δ = +0.159, p = 2.4 × 10⁻⁶; vs. SICA-like: Δ = +0.256, p = 8.5 × 10⁻¹⁰). Greedy own-score search barely beats random at large budgets — it repeatedly deepens brittle-hack lineages. The replication also reproduces the paper's overfitting critique: DGM/SICA-like selection routinely returns agents with perfect *empirical* scores (e.g., 3/3) whose true utility is mediocre, while HGM's pessimistic-quantile best-belief selection does not.

![Fig 1](results/fig1_utility_vs_budget.png)

## 4. The estimator study (novel contribution)

We construct a one-parameter family of CMP estimators spanning the gap between the paper's estimator and CMP's definition. Each clade member's posterior is shrunk toward the pooled clade mean with strength κ (a hierarchical Beta–Binomial), then the expansion score is the **max of member-level Thompson draws**:

- κ → ∞ recovers the paper's pooled mean;
- small κ approaches an unshrunk, definition-faithful clade max.

We also test depth-weighted pooling (descendant evidence weighted γ^depth; γ > 1 up-weights deep descendants, which carry the most metaproductivity signal in principle).

**Results (budget 1600, paired across seeds):**

| estimator | mean utility | vs. pooled |
|---|---|---|
| clade-max, κ=4 | 0.761 | **−0.084, p = 0.0001** |
| clade-max, κ=16 | 0.807 | n.s. |
| clade-max, κ=64 | 0.858 | +0.016, p = 0.35 |
| **pooled (paper)** | 0.842 | — |
| depth-weighted, γ=1.3 | 0.838 | n.s. |
| depth-weighted, γ=1.6 | 0.849 | n.s. |
| depth-weighted, γ=2.0 | 0.820 | n.s. |

Three findings:

1. **Definition-faithful CMP estimation does not help.** No variant significantly beats the pooled mean, in either the standard environment or a high-mismatch variant (p_brittle = 0.45, 60 seeds: max κ=64 vs. pooled, p = 0.78).
2. **Weak shrinkage actively hurts** (κ=4: −0.084, p = 0.0001). An optimistic max over noisy member posteriors concentrates expansions on the currently-best clade, destroying the implicit exploration that evaluation-count-weighted pooling provides.
3. **The dissociation.** The κ=4 max estimator has the *highest* correlation with empirical CMP of all estimators we measured (r = 0.963 vs. 0.939 for pooled) — yet it is the *worst* search guide in the family. **Correlation with empirical CMP, the validation metric used in the paper's Table 1, does not predict search performance.**

![Fig 3](results/fig3_estimator_study.png)

## 5. Why the pooled mean wins

The pooled estimator's evaluation-count weighting looks like a statistical kludge but functions as an exploration mechanism. A clade's Beta posterior Beta(τ(1+n<sup>C</sup><sub>s</sub>), τ(1+n<sup>C</sup><sub>f</sub>)) has variance that shrinks with total clade evidence, so small, fresh clades keep fat posteriors and continue to win Thompson draws occasionally — an automatic optimism-under-uncertainty. A max-based estimator breaks this: one lucky member draw suffices to win, so heavily-evaluated clades with a good member dominate expansion long before the posterior warrants it. In bandit terms, the pooled mean implements something like Thompson sampling on a hierarchical arm, while the naive max implements an over-optimistic best-child heuristic — closer in spirit to the greedy own-score policies HGM was designed to replace, just one level up the tree.

The practical message for self-improving-agent research: **HGM's advantage comes from *clade-level evidence pooling* and *decoupled evaluation*, not from the fidelity of its CMP estimate.** Efforts to improve HGM should target evaluation allocation and widening schedules rather than sharper CMP estimators — and estimator-target correlation should not be used as a proxy for end-to-end search quality.

## 6. Limitations

Simulation only: real self-modifications have semantic structure (code quality, tool design) that a two-scalar latent state cannot capture; task outcomes here are i.i.d. Bernoulli, whereas SWE-bench tasks have heterogeneous, correlated difficulty; and the drift dynamics, while qualitatively matched to the paper's observations, are not fit to real HGM run data. The null results are statements about this environment family at n = 60; small effects (|Δ| < 0.05) could survive. The paper's ε and τ hyperparameters are ambiguous in places (we use a lower-quantile best-belief rule with q = 0.01 and τ = B/b); our replication matches the paper's qualitative claims but is not a line-by-line port of the official code, by design.

## 7. Reproduce

```bash
pip install -r requirements.txt
python -m hgm_lab.run --budgets 200 400 800 1600 --seeds 40 --out results
python -m hgm_lab.sweep --budgets 800 1600 --seeds 60 \
    --configs pooled max:4 max:16 max:64 gamma:1.3 gamma:1.6 gamma:2.0 \
    --out results/sweep.csv
python -m hgm_lab.plots results
python -m hgm_lab.analysis results
```

Total runtime: a few minutes on a laptop. No API keys, no GPUs.

## References

- W. Wang, P. Piękos, N. Li, F. Laakom, Y. Chen, M. Ostaszewski, M. Zhuge, J. Schmidhuber. *Huxley-Gödel Machine: Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine.* arXiv:2510.21614, 2025. Code: [metauto-ai/HGM](https://github.com/metauto-ai/HGM).
- J. Zhang et al. *Darwin Gödel Machine.* arXiv:2505.22954, 2025.
- M. Robeyns et al. *SICA: A Self-Improving Coding Agent.* 2025.
- J. Schmidhuber. *Gödel Machines: Self-Referential Universal Problem Solvers Making Provably Optimal Self-Improvements.* 2003.
- Y. Wang, J.-Y. Audibert, R. Munos. *Algorithms for Infinitely Many-Armed Bandits* (UCB-AIR). NeurIPS 2008.
