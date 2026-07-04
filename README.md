# hgm-lab

**A clean-room replication of the Huxley–Gödel Machine ([arXiv:2510.21614](https://arxiv.org/abs/2510.21614)) in a simulated self-improvement environment — plus an estimator-robustness study the original paper doesn't run.**

The Huxley–Gödel Machine (HGM) searches a tree of self-modifying coding agents, guiding expansion by *clade metaproductivity* (CMP) instead of an agent's own benchmark score. Reproducing its SWE-bench experiments costs ~$5,000 in LLM calls. This repo instead builds a fast simulation that reproduces the paper's core phenomenon — the Metaproductivity–Performance Mismatch — by construction, then:

1. **Replicates** HGM's qualitative claims: clade-guided search beats DGM/SICA-style own-score search, with the gap growing in budget (Δ = +0.16 true utility at budget 1600, p < 10⁻⁵, 40 paired seeds).
2. **Asks a new question:** CMP is *defined* as an expected clade **max**, but the paper *estimates* it with a pooled clade **mean**. Does a definition-faithful estimator search better?
3. **Finds a negative answer with teeth:** max-style estimators never significantly beat the pooled mean, weak-shrinkage variants are significantly *worse* (p = 0.0001), and the worst search guide in the family has the *highest* correlation with empirical CMP — the very validation metric the paper uses to justify its estimator.

Full write-up with methods, tables, and figures: **[REPORT.md](REPORT.md)**.

## Quickstart

```bash
pip install -r requirements.txt
python -m hgm_lab.run --budgets 200 400 800 1600 --seeds 40 --out results
python -m hgm_lab.plots results        # fig1, fig2, summary.csv
python -m hgm_lab.sweep --budgets 1600 --seeds 60 \
    --configs pooled max:4 max:64 gamma:1.6 --out results/sweep.csv
python -m hgm_lab.analysis results     # fig3
```

Runs in minutes on a laptop. Dependencies: numpy, scipy, matplotlib. No API keys.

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

This is an independent, unofficial study. The environment, code, and analysis are original; the HGM algorithm, CMP concept, and baselines follow the descriptions in [Wang et al., 2025](https://arxiv.org/abs/2510.21614) (official code: [metauto-ai/HGM](https://github.com/metauto-ai/HGM)). Nothing here evaluates real coding agents; see REPORT.md §6 for limitations.

## License

MIT
