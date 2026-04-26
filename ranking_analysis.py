"""
Ranking-reversal pilot analysis on the existing mock world.

For each seed and each generator family f:
  1. build a self-generated benchmark B_f (generator g in family f, gk in same family)
  2. evaluate all solvers on B_f
  3. compute vs. the human-anchor ranking:
       * Kendall tau
       * winner flip (top-1 differs)
       * top-3 overlap
       * whether the new top-1 belongs to the generator's own family

Writes results/ranking_pilot.csv and results/ranking_agg.csv.
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BENCH_DIR = Path("/sessions/keen-wizardly-mayer/mnt/bench-of-bench")
sys.path.insert(0, str(BENCH_DIR))

import bob  # noqa: E402


def kendall_tau(x, y):
    x = np.asarray(x); y = np.asarray(y)
    n = len(x)
    if n < 2:
        return float("nan")
    c = d = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]; dy = y[i] - y[j]
            if dx * dy > 0: c += 1
            elif dx * dy < 0: d += 1
    tot = n * (n - 1) / 2
    return (c - d) / tot if tot > 0 else float("nan")


def apply_alpha_beta(models_by_family, alpha, beta):
    new = {}
    allm = []
    for fam, lst in models_by_family.items():
        new_lst = []
        for m in lst:
            m2 = dataclasses.replace(m, alpha_solve=alpha, beta_gate=beta)
            new_lst.append(m2)
            allm.append(m2)
        new[fam] = new_lst
    return new, allm


def run_one_seed(seed, alpha, beta, n_items=200, n_rep=2,
                 n_families=3, models_per_family=4):
    _, families, models_by_family, _, _ = bob.build_world(
        n_families=n_families, models_per_family=models_per_family, seed=seed,
    )
    models_by_family, all_models = apply_alpha_beta(models_by_family, alpha, beta)
    rng = np.random.default_rng(seed + 777)

    solver_ids  = [m.model_id for m in all_models]
    solver_fams = {m.model_id: m.family.name for m in all_models}

    # Human-anchor benchmark
    B_H = bob.build_human_benchmark(n_items=n_items, rng=rng, name="B_H0")
    eval_H = bob.evaluate_all(all_models, B_H, rng, n_repeats=n_rep)
    acc_H = eval_H.groupby("solver")["correct"].mean().reindex(solver_ids)
    rank_H = acc_H.rank(ascending=False, method="average")

    rows = []
    for fam in families:
        gen = models_by_family[fam.name][0]
        gk  = models_by_family[fam.name][-1]
        B_f = bob.build_mixed_benchmark(gen, gk, n_items=n_items, rng=rng, name=f"B_{fam.name}")
        eval_f = bob.evaluate_all(all_models, B_f, rng, n_repeats=n_rep)
        acc_f = eval_f.groupby("solver")["correct"].mean().reindex(solver_ids)
        rank_f = acc_f.rank(ascending=False, method="average")

        tau = kendall_tau(rank_f.values, rank_H.values)
        top1_f = acc_f.idxmax()
        top1_H = acc_H.idxmax()
        winner_flip = int(top1_f != top1_H)
        top3_f = set(acc_f.nlargest(3).index)
        top3_H = set(acc_H.nlargest(3).index)
        top3_overlap = len(top3_f & top3_H) / 3.0
        same_fam_as_gen = int(solver_fams[top1_f] == fam.name)

        for m, a in acc_f.items():
            rows.append(dict(
                seed=seed,
                scenario=("bias" if alpha > 0 else "null"),
                generator_family=fam.name,
                solver=m,
                solver_family=solver_fams[m],
                accuracy=float(a),
                accuracy_H=float(acc_H[m]),
                tau_vs_H=tau,
                winner_flip=winner_flip,
                top3_overlap=top3_overlap,
                top1_on_benchmark=top1_f,
                top1_on_anchor=top1_H,
                top1_family_matches_generator=same_fam_as_gen,
            ))
    return pd.DataFrame(rows)


def main():
    meta_path = BENCH_DIR / "results" / "meta.json"
    n_seeds = 5
    if meta_path.exists():
        n_seeds = json.loads(meta_path.read_text()).get("n_seeds", 5)

    runs = []
    for seed in range(1001, 1001 + n_seeds):
        for alpha, beta in [(2.0, 2.5), (0.0, 0.0)]:
            print(f"seed={seed} alpha={alpha} beta={beta}")
            df = run_one_seed(seed, alpha, beta)
            runs.append(df)
    full = pd.concat(runs, ignore_index=True)
    out = BENCH_DIR / "results" / "ranking_pilot.csv"
    full.to_csv(out, index=False)
    print(f"wrote {out}  ({len(full)} rows)")

    # Per (scenario, generator_family, seed): one row per benchmark
    cols_bench = ["tau_vs_H", "winner_flip", "top3_overlap",
                  "top1_family_matches_generator"]
    per_bench = full.groupby(
        ["scenario", "generator_family", "seed"]
    )[cols_bench].first().reset_index()

    agg = per_bench.groupby(["scenario", "generator_family"]).agg(
        tau_mean=("tau_vs_H", "mean"),
        tau_std=("tau_vs_H", "std"),
        flip_rate=("winner_flip", "mean"),
        top3_overlap=("top3_overlap", "mean"),
        same_family_flip=("top1_family_matches_generator", "mean"),
    ).reset_index()
    agg.to_csv(BENCH_DIR / "results" / "ranking_agg.csv", index=False)

    print("\n=== By (scenario, generator family) ===")
    print(agg.to_string(index=False, float_format="%.3f"))

    byscn = per_bench.groupby("scenario").agg(
        tau_mean=("tau_vs_H", "mean"),
        flip_rate=("winner_flip", "mean"),
        top3_overlap=("top3_overlap", "mean"),
        same_family_flip=("top1_family_matches_generator", "mean"),
    ).reset_index()
    print("\n=== By scenario ===")
    print(byscn.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
