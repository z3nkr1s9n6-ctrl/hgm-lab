"""Simulated self-improving-agent environment.

Models the tree-search problem of Wang et al. (2025), "Huxley-Godel Machine"
(arXiv:2510.21614), without LLM calls. Each agent node carries two latent
scalars:

    u in (0,1): utility      -- probability of solving a random benchmark task
    s in (0,1): meta-skill   -- quality of the agent's *self-modification* ability

A child's meta-skill drifts from the parent's; a child's utility improves in
expectation iff the parent's meta-skill is high. Crucially, with probability
`p_brittle` a self-modification is a "benchmark hack": utility jumps but
meta-skill collapses. This reproduces the Metaproductivity-Performance
Mismatch (MPM) the paper documents: an agent's own score is a weak signal of
its clade's long-term potential.

Actions (each consumes one unit of budget):
    expand(a)   -> new child of a
    evaluate(a) -> Bernoulli(u_a) task outcome recorded on a
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class Agent:
    idx: int
    parent: int | None
    depth: int
    u: float                      # latent utility (hidden from policies)
    s: float                      # latent meta-skill (hidden from policies)
    n_success: int = 0
    n_failure: int = 0
    children: list = field(default_factory=list)

    @property
    def n_evals(self) -> int:
        return self.n_success + self.n_failure

    @property
    def empirical_mean(self) -> float:
        return self.n_success / self.n_evals if self.n_evals else 0.0


@dataclass
class EnvConfig:
    u0: float = 0.35              # root utility
    s0: float = 0.50              # root meta-skill
    delta: float = 0.16           # utility drift per unit of (s - s_pivot)
    s_pivot: float = 0.45         # meta-skill level at which drift is neutral
    sigma_u: float = 0.06         # utility noise
    sigma_s: float = 0.08         # meta-skill drift noise
    p_brittle: float = 0.25       # prob. a modification is a benchmark hack
    brittle_u_boost: float = 0.10 # hack: immediate utility jump ...
    brittle_s_drop: float = 0.30  # ... at the cost of meta-skill collapse
    u_clip: tuple = (0.02, 0.98)
    s_clip: tuple = (0.02, 0.98)


class SelfImprovementEnv:
    """Tree of simulated agents with hidden (u, s) dynamics."""

    def __init__(self, cfg: EnvConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        root = Agent(idx=0, parent=None, depth=0, u=cfg.u0, s=cfg.s0)
        self.agents = [root]

    # ---------------------------------------------------------------- actions
    def expand(self, parent_idx: int) -> int:
        cfg, rng = self.cfg, self.rng
        p = self.agents[parent_idx]
        brittle = rng.random() < cfg.p_brittle
        du = cfg.delta * (p.s - cfg.s_pivot) + cfg.sigma_u * rng.standard_normal()
        ds = cfg.sigma_s * rng.standard_normal()
        if brittle:
            du += cfg.brittle_u_boost
            ds -= cfg.brittle_s_drop
        child = Agent(
            idx=len(self.agents),
            parent=parent_idx,
            depth=p.depth + 1,
            u=float(np.clip(p.u + du, *cfg.u_clip)),
            s=float(np.clip(p.s + ds, *cfg.s_clip)),
        )
        self.agents.append(child)
        p.children.append(child.idx)
        return child.idx

    def evaluate(self, idx: int) -> bool:
        a = self.agents[idx]
        ok = self.rng.random() < a.u
        if ok:
            a.n_success += 1
        else:
            a.n_failure += 1
        return ok

    # ---------------------------------------------------------------- queries
    def clade(self, idx: int) -> list:
        """Indices of the subtree rooted at idx (inclusive)."""
        out, stack = [], [idx]
        while stack:
            i = stack.pop()
            out.append(i)
            stack.extend(self.agents[i].children)
        return out

    def clade_counts(self, idx: int):
        ns = nf = 0
        for i in self.clade(idx):
            ns += self.agents[i].n_success
            nf += self.agents[i].n_failure
        return ns, nf

    def true_utility(self, idx: int) -> float:
        return self.agents[idx].u

    def empirical_cmp(self, idx: int):
        """Paper's Appendix-D target: max empirical mean within the clade,
        root excluded. None if no evaluated descendant exists."""
        best = None
        for i in self.clade(idx):
            if i == idx:
                continue
            a = self.agents[i]
            if a.n_evals:
                m = a.empirical_mean
                best = m if best is None else max(best, m)
        return best
