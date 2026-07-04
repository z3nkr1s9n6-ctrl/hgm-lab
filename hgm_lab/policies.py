"""Search policies over the simulated self-improvement tree.

Implemented policies
--------------------
hgm        : Algorithm 1 of arXiv:2510.21614. UCB-Air widening, Thompson
             sampling on *pooled clade counts* (their CMP-hat), tau scheduler,
             best-belief final selection.
hgm_max    : OUR CONTRIBUTION. CMP is *defined* as an expected clade MAX,
             but the paper estimates it with a pooled clade MEAN. We estimate
             the max directly: hierarchical Beta-Binomial shrinkage toward the
             clade mean, then Thompson-sample each clade member and take the
             clade maximum as the expansion score.
hgm_gamma  : ablation - pooled clade counts with depth-discount gamma
             (gamma=1 recovers hgm; gamma<1 tends toward self-score greed).
dgm_like   : DGM-style baseline - parent sampled proportional to
             score/(1+#children); each new child immediately evaluated k times.
sica_like  : SICA-style greedy baseline - always expand current best empirical
             agent; child immediately evaluated k times.
uniform    : uniform random expansion/evaluation (sanity floor).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy import stats

from .env import SelfImprovementEnv


@dataclass
class PolicyConfig:
    budget: int = 800          # total actions (expansions + single-task evals)
    alpha: float = 0.6         # UCB-Air widening exponent
    eps_quantile: float = 0.01 # lower-quantile for best-belief final selection
    kappa: float = 4.0         # hgm_max: shrinkage prior strength
    gamma: float = 1.0         # hgm_gamma: depth discount
    k_batch: int = 10          # dgm/sica: evals given to each new child
    seed_expansions: int = 5   # initial root expansions (paper's async init)


# ----------------------------------------------------------------- selection
def best_belief(env: SelfImprovementEnv, q: float) -> int:
    """argmax over agents of the q-lower-quantile of Beta(1+ns, 1+nf)."""
    best, best_val = 0, -1.0
    for a in env.agents:
        val = stats.beta.ppf(q, 1 + a.n_success, 1 + a.n_failure)
        if val > best_val:
            best, best_val = a.idx, val
    return best


def best_empirical(env: SelfImprovementEnv) -> int:
    best, best_val = 0, -1.0
    for a in env.agents:
        if a.n_evals and a.empirical_mean > best_val:
            best, best_val = a.idx, a.empirical_mean
    return best


# ----------------------------------------------------------------- HGM family
def _tau(budget: int, remaining: int) -> float:
    return budget / max(remaining, 1)


def run_hgm(env, cfg: PolicyConfig, rng, estimator: str = "pooled"):
    """estimator in {pooled, max, gamma}."""
    B = cfg.budget
    n_evals_total = 0
    for _ in range(cfg.seed_expansions):
        env.expand(0)
    b_used = cfg.seed_expansions

    while b_used < B:
        remaining = B - b_used
        tau = _tau(B, remaining)
        m = len(env.agents)
        if n_evals_total ** cfg.alpha >= m:
            # ---- expand: score each node by its clade statistic
            scores = np.empty(m)
            for a in env.agents:
                i = a.idx
                if estimator == "pooled":
                    ns, nf = env.clade_counts(i)
                    scores[i] = rng.beta(tau * (1 + ns), tau * (1 + nf))
                elif estimator == "gamma":
                    ns = nf = 0.0
                    d0 = a.depth
                    for j in env.clade(i):
                        w = cfg.gamma ** (env.agents[j].depth - d0)
                        ns += w * env.agents[j].n_success
                        nf += w * env.agents[j].n_failure
                    scores[i] = rng.beta(tau * (1 + ns), tau * (1 + nf))
                elif estimator == "max":
                    # hierarchical shrinkage toward the pooled clade mean,
                    # then clade-max of member-level Thompson draws
                    ns_c, nf_c = env.clade_counts(i)
                    m_c = (1 + ns_c) / (2 + ns_c + nf_c)
                    smax = 0.0
                    for j in env.clade(i):
                        aj = env.agents[j]
                        alpha_j = cfg.kappa * m_c + aj.n_success
                        beta_j = cfg.kappa * (1 - m_c) + aj.n_failure
                        smax = max(smax, rng.beta(tau * alpha_j, tau * beta_j))
                    scores[i] = smax
                else:
                    raise ValueError(estimator)
            env.expand(int(np.argmax(scores)))
        else:
            # ---- evaluate: Thompson sampling on own counts
            draws = [rng.beta(tau * (1 + a.n_success), tau * (1 + a.n_failure))
                     for a in env.agents]
            env.evaluate(int(np.argmax(draws)))
            n_evals_total += 1
        b_used += 1
    return best_belief(env, cfg.eps_quantile)


# ----------------------------------------------------------------- baselines
def run_dgm_like(env, cfg: PolicyConfig, rng):
    b_used = 0
    while b_used < cfg.budget:
        # parent probability ~ empirical score / (1 + #children); unevaluated
        # agents get the prior mean 0.5
        w = np.array([
            ((a.n_success + 1) / (a.n_evals + 2)) / (1 + len(a.children))
            for a in env.agents])
        parent = rng.choice(len(env.agents), p=w / w.sum())
        child = env.expand(int(parent))
        b_used += 1
        for _ in range(min(cfg.k_batch, cfg.budget - b_used)):
            env.evaluate(child)
            b_used += 1
    return best_empirical(env)


def run_sica_like(env, cfg: PolicyConfig, rng):
    b_used = 0
    while b_used < cfg.budget:
        parent = best_empirical(env)
        child = env.expand(parent)
        b_used += 1
        for _ in range(min(cfg.k_batch, cfg.budget - b_used)):
            env.evaluate(child)
            b_used += 1
    return best_empirical(env)


def run_uniform(env, cfg: PolicyConfig, rng):
    b_used = 0
    while b_used < cfg.budget:
        if rng.random() < 0.15:
            env.expand(int(rng.integers(len(env.agents))))
        else:
            env.evaluate(int(rng.integers(len(env.agents))))
        b_used += 1
    return best_belief(env, cfg.eps_quantile)


POLICIES = {
    "hgm":       lambda e, c, r: run_hgm(e, c, r, "pooled"),
    "hgm_max":   lambda e, c, r: run_hgm(e, c, r, "max"),
    "hgm_gamma": lambda e, c, r: run_hgm(e, c, r, "gamma"),
    "dgm_like":  run_dgm_like,
    "sica_like": run_sica_like,
    "uniform":   run_uniform,
}
