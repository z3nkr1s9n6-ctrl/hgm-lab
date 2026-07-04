"""Hyperparameter sweep for the gamma and kappa variants."""

import argparse, csv
import numpy as np
from pathlib import Path
from .env import SelfImprovementEnv, EnvConfig
from .policies import PolicyConfig, run_hgm

ap = argparse.ArgumentParser()
ap.add_argument("--budgets", type=int, nargs="+", required=True)
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--seed-start", type=int, default=0)
ap.add_argument("--configs", nargs="+", required=True,
                help="e.g. gamma:0.7 gamma:1.3 max:16 pooled")
ap.add_argument("--out", required=True)
ap.add_argument("--append", action="store_true")
ap.add_argument("--hard", action="store_true", help="high-mismatch environment")
args = ap.parse_args()

out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
f = open(out, "a" if args.append else "w", newline="")
w = csv.writer(f)
if not args.append:
    w.writerow(["config", "budget", "seed", "final_true_u"])

for budget in args.budgets:
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        for cfgstr in args.configs:
            parts = cfgstr.split(":")
            est, hp = parts[0], (float(parts[1]) if len(parts) > 1 else None)
            pc = PolicyConfig(budget=budget)
            if est == "gamma":
                pc.gamma = hp
            elif est == "max":
                pc.kappa = hp
            rng = np.random.default_rng(50_000 * budget + 100 * seed + hash(cfgstr) % 89)
            ecfg = EnvConfig(p_brittle=0.45, brittle_u_boost=0.14, brittle_s_drop=0.35,
                             delta=0.20, sigma_u=0.04) if args.hard else EnvConfig()
            env = SelfImprovementEnv(ecfg, np.random.default_rng(
                777_000 + 1000 * budget + seed))  # same env seeds as main run
            final = run_hgm(env, pc, rng, est if est in ("pooled", "gamma", "max") else "pooled")
            w.writerow([cfgstr, budget, seed, f"{env.true_utility(final):.4f}"])
    print("budget", budget, "done", flush=True)
f.close()
print("wrote", out)
