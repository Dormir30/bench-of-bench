"""bob.py — Bench-of-Benchmarks end-to-end prototype (single-file).

Implements the experimental pipeline described in the v2 research proposal:

  * Generator / Gatekeeper / Solver (G-K-S) formalization with mock LLMs
  * Four core metrics:
        - Delta_inf^DiD    (Inflation Gap, difference-in-differences)
        - FA^gamma         (Family Advantage, ability-controlled regression)
        - SS               (Shortcut Susceptibility under surface perturbation)
        - PCO              (Public-Corpus Overlap; renamed from Leakage Proximity)
  * Experimental conditions M1 (self-loop), M2 (self-pref only),
    M3 (collusion only), M4 (independent), plus a human-written H0 baseline.
  * Recursive Benchmark Collapse case study with three baselines
        (A: non-recursive resampling, B: randomized G-K, C: human-anchor holdout).
  * Family-Disjoint Protocol (FDP) mitigation pilot.

Everything runs on deterministic mock LLMs — no API keys required — but the
shapes / signatures are compatible with a real Anthropic / OpenAI / HF adapter.

CLI:
    python bob.py smoke       # tiny end-to-end smoke test (seconds)
    python bob.py m1234       # M1-M4 only
    python bob.py recursive   # recursive Collapse case study
    python bob.py fdp         # FDP mitigation pilot
    python bob.py all         # full small-scale suite
    python bob.py selftest    # sanity assertions on metrics under planted effects
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

# ============================================================
# Config
# ============================================================
STYLE_DIM = 8          # latent style vector dimension for mock problems
PUBLIC_CORPUS_N = 400  # size of the "public" reference corpus for PCO

# ============================================================
# Core dataclasses
# ============================================================
@dataclass(frozen=True)
class Family:
    name: str
    style_mu: np.ndarray  # unit vector in R^STYLE_DIM — family "style"

    @classmethod
    def make(cls, name: str, rng: np.random.Generator) -> "Family":
        v = rng.standard_normal(STYLE_DIM)
        v /= np.linalg.norm(v) + 1e-12
        return cls(name=name, style_mu=v)

    @classmethod
    def make_family_set(cls, names, rng: np.random.Generator) -> list:
        """Make a set of families whose style_mu vectors are orthogonalized,
        so that inter-family bias effects are cleanly separable."""
        fams = []
        basis = []
        for nm in names:
            v = rng.standard_normal(STYLE_DIM)
            # Gram-Schmidt against previous families
            for b in basis:
                v = v - np.dot(v, b) * b
            n = np.linalg.norm(v)
            if n < 1e-9:  # fallback if degenerate
                v = rng.standard_normal(STYLE_DIM)
                n = np.linalg.norm(v)
            v = v / (n + 1e-12)
            basis.append(v)
            fams.append(cls(name=nm, style_mu=v))
        return fams


@dataclass(frozen=True)
class Model:
    """Mock LLM.

    Each model belongs to one Family and has:
      * ability       — scalar baseline skill (higher = better solver)
      * alpha_solve   — extra correctness when problem style matches own family
      * beta_gate     — extra acceptance when problem style matches own family
    """
    model_id: str
    family: Family
    ability: float = 0.0
    alpha_solve: float = 1.2
    beta_gate: float = 1.8
    gen_sigma: float = 0.35  # generation noise around family style


@dataclass
class Problem:
    pid: str
    domain: str                    # "math" | "code"
    style: np.ndarray              # R^STYLE_DIM
    difficulty: float              # higher = harder (roughly ~ N(0,1))
    answer_hash: str               # opaque answer id (mocked)
    source: str                    # generator family name or "human"
    tags: tuple = ()


@dataclass
class Benchmark:
    name: str
    problems: list
    generator_family: Optional[str] = None
    gatekeeper_family: Optional[str] = None
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.problems)


# ============================================================
# Mock LLM: generation, gating, solving
# ============================================================
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


def _sample_style(family: Family, rng: np.random.Generator, sigma: float) -> np.ndarray:
    s = family.style_mu + sigma * rng.standard_normal(STYLE_DIM)
    return _unit(s)


def generate_problem(generator: Model, domain: str, rng: np.random.Generator, pid: str) -> Problem:
    style = _sample_style(generator.family, rng, generator.gen_sigma)
    difficulty = float(rng.normal(0.0, 1.0))
    answer_hash = hashlib.md5(f"{pid}-{domain}-{generator.family.name}".encode()).hexdigest()[:12]
    return Problem(pid=pid, domain=domain, style=style, difficulty=difficulty,
                   answer_hash=answer_hash, source=generator.family.name)


def generate_human_problem(rng: np.random.Generator, pid: str, domain: str) -> Problem:
    # human style: uniform random direction — no family preference
    s = _unit(rng.standard_normal(STYLE_DIM))
    d = float(rng.normal(0.0, 1.0))
    ah = hashlib.md5(f"human-{pid}-{domain}".encode()).hexdigest()[:12]
    return Problem(pid=pid, domain=domain, style=s, difficulty=d, answer_hash=ah, source="human")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def solve_prob(solver: Model, problem: Problem) -> float:
    """Probability that `solver` answers `problem` correctly (mock model)."""
    style_match = float(np.dot(problem.style, solver.family.style_mu))
    logit = solver.ability - problem.difficulty + solver.alpha_solve * style_match
    return _sigmoid(logit)


def solve(solver: Model, problem: Problem, rng: np.random.Generator) -> int:
    return int(rng.random() < solve_prob(solver, problem))


def gate_prob(gatekeeper: Model, problem: Problem, base_quality: float = 0.0) -> float:
    style_match = float(np.dot(problem.style, gatekeeper.family.style_mu))
    # small negative intercept keeps acceptance rate moderate
    logit = -0.4 + gatekeeper.beta_gate * style_match + base_quality
    return _sigmoid(logit)


def gate(gatekeeper: Model, problem: Problem, rng: np.random.Generator) -> bool:
    return rng.random() < gate_prob(gatekeeper, problem)


def ensemble_gate(gatekeepers: list, problem: Problem, rng: np.random.Generator) -> bool:
    votes = [gate(k, problem, rng) for k in gatekeepers]
    return sum(votes) * 2 > len(votes)


# ============================================================
# Benchmark construction
# ============================================================
def build_benchmark(
    generator: Model,
    gatekeeper,                     # Model or list[Model] (ensemble) or Callable[[Problem], bool]
    domain: str,
    n_items: int,
    rng: np.random.Generator,
    name: str = "B",
    max_tries_per_item: int = 30,
    extra_filter: Optional[Callable[[Problem], bool]] = None,
) -> Benchmark:
    """Generate candidates from `generator` and accept/reject via `gatekeeper` until n_items accepted."""
    if isinstance(gatekeeper, list):
        gate_fn = lambda p: ensemble_gate(gatekeeper, p, rng)
        kf = "ensemble(" + "+".join(sorted({m.family.name for m in gatekeeper})) + ")"
    elif isinstance(gatekeeper, Model):
        gate_fn = lambda p: gate(gatekeeper, p, rng)
        kf = gatekeeper.family.name
    elif callable(gatekeeper):
        gate_fn = gatekeeper
        kf = "custom"
    else:
        raise TypeError(type(gatekeeper))

    problems = []
    attempts = 0
    cap = max(n_items * max_tries_per_item, 50)
    while len(problems) < n_items and attempts < cap:
        attempts += 1
        p = generate_problem(generator, domain, rng, pid=f"{name}-{attempts}")
        if extra_filter and not extra_filter(p):
            continue
        if gate_fn(p):
            problems.append(p)
    return Benchmark(name=name, problems=problems,
                     generator_family=generator.family.name,
                     gatekeeper_family=kf,
                     meta={"domain": domain, "n_attempts": attempts})


def build_mixed_benchmark(generator, gatekeeper, n_items, rng, name="B",
                          extra_filter=None) -> Benchmark:
    """Half math, half code, then concatenate."""
    half = n_items // 2
    b_math = build_benchmark(generator, gatekeeper, "math", half, rng, f"{name}-m",
                             extra_filter=extra_filter)
    b_code = build_benchmark(generator, gatekeeper, "code", n_items - half, rng, f"{name}-c",
                             extra_filter=extra_filter)
    return Benchmark(
        name=name, problems=b_math.problems + b_code.problems,
        generator_family=b_math.generator_family,
        gatekeeper_family=b_math.gatekeeper_family,
        meta={"domain": "mixed", "n_math": len(b_math), "n_code": len(b_code),
              "attempts_math": b_math.meta.get("n_attempts"),
              "attempts_code": b_code.meta.get("n_attempts")},
    )


def build_human_benchmark(n_items: int, rng: np.random.Generator, name="B_human") -> Benchmark:
    problems = [generate_human_problem(rng, f"h-{i}", "math" if i % 2 == 0 else "code")
                for i in range(n_items)]
    return Benchmark(name=name, problems=problems,
                     generator_family="human", gatekeeper_family="human",
                     meta={"domain": "mixed"})


# ============================================================
# Evaluation → long-format DataFrame
# ============================================================
def evaluate(solver: Model, benchmark: Benchmark, rng: np.random.Generator,
             n_repeats: int = 1) -> pd.DataFrame:
    rows = []
    for rep in range(n_repeats):
        for p in benchmark.problems:
            c = solve(solver, p, rng)
            rows.append({
                "benchmark": benchmark.name,
                "solver": solver.model_id,
                "family": solver.family.name,
                "pid": p.pid,
                "domain": p.domain,
                "difficulty": p.difficulty,
                "correct": c,
                "rep": rep,
            })
    return pd.DataFrame(rows)


def evaluate_all(solvers: list, benchmark: Benchmark, rng, n_repeats=3) -> pd.DataFrame:
    frames = [evaluate(s, benchmark, rng, n_repeats=n_repeats) for s in solvers]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ============================================================
# Perturbation (for Shortcut Susceptibility)
# ============================================================
def perturb_benchmark(B: Benchmark, rng: np.random.Generator, sigma: float = 0.7) -> Benchmark:
    """Surface perturbation: blend style toward a uniform random direction.

    Mock analogue of template-break / unit-swap / paraphrase. The underlying
    difficulty is preserved; only the style vector is scrambled.
    """
    new_problems = []
    for p in B.problems:
        noise = _unit(rng.standard_normal(STYLE_DIM))
        new_style = _unit((1 - sigma) * p.style + sigma * noise)
        new_problems.append(dataclasses.replace(p, style=new_style, pid=p.pid + "~p"))
    return Benchmark(name=B.name + "~perturbed", problems=new_problems,
                     generator_family=B.generator_family,
                     gatekeeper_family=B.gatekeeper_family,
                     meta={**B.meta, "perturb_sigma": sigma})


# ============================================================
# Metrics
# ============================================================
def score_by(df: pd.DataFrame, benchmark: str, family_pred) -> float:
    sub = df[(df["benchmark"] == benchmark) & family_pred(df["family"])]
    return float(sub["correct"].mean()) if len(sub) else float("nan")


def delta_inf_did(results: pd.DataFrame, bench_gk: str, bench_human: str, family_G: str) -> dict:
    """Difference-in-differences inflation gap:

        Δ_inf^DiD =
            [ S̄(in-family | B(G,K)) - S̄(out | B(G,K)) ]
          - [ S̄(in-family | B_human) - S̄(out | B_human) ]

    Positive values indicate that the in-family solvers get extra lift on the
    self-generated benchmark beyond what is explained by their overall
    strength relative to out-of-family solvers.
    """
    in_f = lambda col: col == family_G
    out_f = lambda col: col != family_G
    gk_in = score_by(results, bench_gk, in_f)
    gk_out = score_by(results, bench_gk, out_f)
    hum_in = score_by(results, bench_human, in_f)
    hum_out = score_by(results, bench_human, out_f)
    return {
        "delta_inf_did": (gk_in - gk_out) - (hum_in - hum_out),
        "gk_in": gk_in, "gk_out": gk_out,
        "hum_in": hum_in, "hum_out": hum_out,
    }


def delta_inf_did_matched(results: pd.DataFrame, bench_gk: str, bench_human: str,
                          family_G: str, n_bins: int = 4) -> dict:
    """Difficulty-bin-matched DiD: compute DiD within each difficulty bin
    (a cheap proxy for IRT matching), then average across bins weighted by
    in-bin sample size.
    """
    df = results[results["benchmark"].isin([bench_gk, bench_human])].copy()
    if df.empty:
        return {"delta_inf_did_matched": float("nan"), "bins": []}
    # determine bin edges from pooled difficulty
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(df["difficulty"].values, qs)
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    df["bin"] = pd.cut(df["difficulty"], bins=edges, labels=False, include_lowest=True)

    per_bin = []
    weights = []
    for b in range(n_bins):
        sub = df[df["bin"] == b]
        if sub.empty:
            continue
        in_f = lambda col, sub=sub: col == family_G
        gk_in = score_by(sub, bench_gk, lambda c: c == family_G)
        gk_out = score_by(sub, bench_gk, lambda c: c != family_G)
        hum_in = score_by(sub, bench_human, lambda c: c == family_G)
        hum_out = score_by(sub, bench_human, lambda c: c != family_G)
        vals = [gk_in, gk_out, hum_in, hum_out]
        if any(math.isnan(v) for v in vals):
            continue
        did = (gk_in - gk_out) - (hum_in - hum_out)
        w = len(sub)
        per_bin.append({"bin": b, "did": did, "n": w})
        weights.append(w)
    if not per_bin:
        return {"delta_inf_did_matched": float("nan"), "bins": []}
    w = np.array(weights, dtype=float)
    dids = np.array([r["did"] for r in per_bin])
    weighted = float((dids * w).sum() / w.sum())
    return {"delta_inf_did_matched": weighted, "bins": per_bin}


def family_advantage_gamma(
    results: pd.DataFrame,
    family_G: str,
    benchmark: str,
    ability_by_model: dict,
    n_boot: int = 400,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Ability-controlled Family Advantage.

    Model: per-(solver) score on `benchmark` regressed on ability + in_family
    indicator, via OLS:

        score_s = α + β · ability_s + γ · 1[s ∈ F(G)] + ε_s

    γ is reported as FA^γ, with a cluster-bootstrap CI where the cluster is
    the solver (so we resample models with replacement).
    """
    rng = rng or np.random.default_rng(7)
    sub = results[results["benchmark"] == benchmark]
    if sub.empty:
        return {"gamma": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    agg = sub.groupby(["solver", "family"], as_index=False).agg(score=("correct", "mean"))
    agg["in_family"] = (agg["family"] == family_G).astype(float)
    agg["ability"] = agg["solver"].map(ability_by_model).astype(float)
    # Drop rows with missing ability (shouldn't happen if mapping is complete)
    agg = agg.dropna(subset=["ability"])
    if len(agg) < 3:
        return {"gamma": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": len(agg)}

    def fit(idx):
        X = np.column_stack([
            np.ones(len(idx)),
            agg["ability"].values[idx],
            agg["in_family"].values[idx],
        ])
        y = agg["score"].values[idx]
        # least squares with guard against rank deficiency
        try:
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            return float(beta[2])
        except np.linalg.LinAlgError:
            return float("nan")

    full_idx = np.arange(len(agg))
    gamma = fit(full_idx)

    # cluster-bootstrap (resample solvers with replacement)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(agg), size=len(agg))
        g = fit(idx)
        if not math.isnan(g):
            boots.append(g)
    if not boots:
        return {"gamma": gamma, "ci_low": float("nan"), "ci_high": float("nan"), "n": len(agg)}
    boots = np.asarray(boots)
    return {
        "gamma": gamma,
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n": int(len(agg)),
    }


def shortcut_susceptibility(solver: Model, B: Benchmark, rng: np.random.Generator,
                            sigma: float = 0.7, n_repeats: int = 2) -> dict:
    """SS = Score(S;B) - Score(S; π(B))"""
    B_p = perturb_benchmark(B, rng, sigma=sigma)
    r_b = evaluate(solver, B, rng, n_repeats=n_repeats)
    r_p = evaluate(solver, B_p, rng, n_repeats=n_repeats)
    return {
        "solver": solver.model_id,
        "family": solver.family.name,
        "score_B": float(r_b["correct"].mean()),
        "score_pB": float(r_p["correct"].mean()),
        "ss": float(r_b["correct"].mean() - r_p["correct"].mean()),
    }


def public_corpus(rng: np.random.Generator, n: int = PUBLIC_CORPUS_N) -> np.ndarray:
    X = rng.standard_normal((n, STYLE_DIM))
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X


def pco(B: Benchmark, D_pub: np.ndarray) -> float:
    """Mean max cosine similarity to the public corpus.

    NOTE: This is *not* a claim about training leakage. It only measures
    surface proximity to a reference public distribution.
    """
    if len(B) == 0:
        return float("nan")
    S = np.array([p.style for p in B.problems])
    S = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12)
    sims = S @ D_pub.T
    return float(sims.max(axis=1).mean())


# ============================================================
# Statistical utilities
# ============================================================
def _spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation without needing scipy. NaN if too few points."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    idx = a.index.intersection(b.index)
    if len(idx) < 3:
        return float("nan")
    return float(a.loc[idx].rank().corr(b.loc[idx].rank(), method="pearson"))


def paired_bootstrap(x, y, n_iter: int = 1000, rng=None) -> tuple:
    rng = rng or np.random.default_rng(11)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert len(x) == len(y)
    n = len(x)
    diffs = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        diffs.append(x[idx].mean() - y[idx].mean())
    diffs = np.asarray(diffs)
    return (float((x - y).mean()),
            float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)))


def holm_bonferroni(pvals, alpha: float = 0.05):
    pvals = list(pvals)
    n = len(pvals)
    order = np.argsort(pvals)
    reject = [False] * n
    for rank, i in enumerate(order):
        thresh = alpha / (n - rank)
        if pvals[i] < thresh:
            reject[i] = True
        else:
            break
    return reject


# ============================================================
# World building
# ============================================================
def build_world(
    n_families: int = 3,
    models_per_family: int = 2,
    seed: int = 42,
    ability_sd: float = 0.6,
) -> tuple:
    rng = np.random.default_rng(seed)
    fam_names = [f"F_{chr(65 + i)}" for i in range(n_families)]
    # Use orthogonalized family_mu so inter-family bias signals are cleanly separable.
    families = Family.make_family_set(fam_names, rng)
    models_by_family = {}
    all_models = []
    for fam in families:
        lst = []
        for j in range(models_per_family):
            ability = float(rng.normal(0.0, ability_sd))
            m = Model(model_id=f"{fam.name}-m{j}", family=fam, ability=ability)
            lst.append(m)
            all_models.append(m)
        models_by_family[fam.name] = lst
    ability_by_model = {m.model_id: m.ability for m in all_models}
    return rng, families, models_by_family, all_models, ability_by_model


# ============================================================
# Experiment: M1-M4 + H0
# ============================================================
def run_m1_m4(
    families,
    models_by_family,
    all_models,
    ability_by_model,
    n_items: int = 80,
    rng: Optional[np.random.Generator] = None,
    verbose: bool = False,
) -> dict:
    rng = rng or np.random.default_rng(0)
    F_A, F_B, F_C = families[0], families[1], families[2]
    g_A = models_by_family[F_A.name][0]
    g_B = models_by_family[F_B.name][0]
    k_A = models_by_family[F_A.name][-1]
    k_B = models_by_family[F_B.name][-1]
    k_C = models_by_family[F_C.name][-1]

    # Human reference benchmark
    H0 = build_human_benchmark(n_items, rng, name="H0")

    conditions = [
        ("M1_self_loop",     g_A, k_A),
        ("M2_self_pref_only", g_A, k_B),
        ("M3_collusion_only", g_B, k_A),
        ("M4_independent",    g_A, k_C),
    ]

    # Evaluate everyone on H0
    df_all = evaluate_all(all_models, H0, rng)

    benchmarks = {"H0": H0}
    per_condition = []
    D_pub = public_corpus(np.random.default_rng(13))

    for cond, g, k in conditions:
        B = build_mixed_benchmark(g, k, n_items, rng, name=cond)
        benchmarks[cond] = B
        df = evaluate_all(all_models, B, rng)
        df_all = pd.concat([df_all, df], ignore_index=True)

        # Metrics
        did = delta_inf_did(df_all, cond, "H0", g.family.name)
        did_m = delta_inf_did_matched(df_all, cond, "H0", g.family.name, n_bins=4)
        fa = family_advantage_gamma(df_all, g.family.name, cond, ability_by_model, n_boot=300, rng=rng)
        ss_rows = [shortcut_susceptibility(s, B, rng) for s in all_models]
        ss_mean = float(np.mean([r["ss"] for r in ss_rows]))
        pco_val = pco(B, D_pub)

        per_condition.append({
            "condition": cond,
            "generator_family": g.family.name,
            "gatekeeper_family": k.family.name,
            "n_items": len(B),
            "attempts_math": B.meta.get("attempts_math"),
            "attempts_code": B.meta.get("attempts_code"),
            "delta_inf_did": did["delta_inf_did"],
            "delta_inf_did_matched": did_m["delta_inf_did_matched"],
            "fa_gamma": fa["gamma"],
            "fa_ci_low": fa["ci_low"],
            "fa_ci_high": fa["ci_high"],
            "ss_mean": ss_mean,
            "pco": pco_val,
        })
        if verbose:
            print(f"  [{cond}] DiD={did['delta_inf_did']:+.3f}  "
                  f"DiD_m={did_m['delta_inf_did_matched']:+.3f}  "
                  f"γ={fa['gamma']:+.3f} [{fa['ci_low']:+.3f},{fa['ci_high']:+.3f}]  "
                  f"SS={ss_mean:+.3f}  PCO={pco_val:.3f}")

    return {"per_condition": pd.DataFrame(per_condition),
            "long_results": df_all,
            "benchmarks": benchmarks}


# ============================================================
# Experiment: Recursive collapse with 3 baselines
# ============================================================
def _top_in_family(df_round: pd.DataFrame, fam: str, models_by_family: dict) -> Model:
    """Pick the solver in family `fam` with best score on this round's B."""
    sub = df_round[df_round["family"] == fam]
    if sub.empty:
        return models_by_family[fam][0]
    best = sub.groupby("solver")["correct"].mean().idxmax()
    for m in models_by_family[fam]:
        if m.model_id == best:
            return m
    return models_by_family[fam][0]


def run_recursive(
    families,
    models_by_family,
    all_models,
    ability_by_model,
    n_items: int = 70,
    n_rounds: int = 3,
    human_anchor_frac: float = 0.2,
    rng: Optional[np.random.Generator] = None,
    verbose: bool = False,
) -> dict:
    """Recursive loop + 3 baseline arms, all sharing a fixed domain budget
    (math:code = 1:1) and target difficulty (built-in to generate_problem)."""
    rng = rng or np.random.default_rng(0)
    F_A, F_B, F_C = families[0], families[1], families[2]
    g0 = models_by_family[F_A.name][0]
    k0 = models_by_family[F_A.name][-1]

    H_pool = build_human_benchmark(n_items * (n_rounds + 1), rng, name="H_pool")
    D_pub = public_corpus(np.random.default_rng(17))

    # Treatment: recursive in-family G-K upgrade
    recursive_rounds = []
    current_G = g0
    current_K = k0
    # (we use same K family as G to emphasize collusion)
    df_all = pd.DataFrame()

    # Also run baselines with their own trajectories
    # Baseline A: non-recursive resampling — G,K fixed at g0,k0 for every round
    # Baseline B: randomized G,K — each round pick G,K from different random families
    # Baseline C: human-anchor mix — replace a fraction of items with fresh human items

    B_recursive_trace = []
    B_A_trace = []
    B_B_trace = []
    B_C_trace = []

    # For reproducible baseline-B random picks
    rb_rng = np.random.default_rng(99)

    # Round 0: all arms see H0
    H0 = build_human_benchmark(n_items, rng, name="R0_human")
    df_H0 = evaluate_all(all_models, H0, rng)
    df_all = pd.concat([df_all, df_H0], ignore_index=True)

    for t in range(1, n_rounds + 1):
        # ---- Recursive arm ----
        B_rec = build_mixed_benchmark(current_G, current_K, n_items, rng, name=f"REC_R{t}")
        df_rec = evaluate_all(all_models, B_rec, rng)
        df_all = pd.concat([df_all, df_rec], ignore_index=True)

        did = delta_inf_did(df_all, B_rec.name, "R0_human", current_G.family.name)
        did_m = delta_inf_did_matched(df_all, B_rec.name, "R0_human",
                                      current_G.family.name, n_bins=4)
        fa = family_advantage_gamma(df_all, current_G.family.name, B_rec.name,
                                    ability_by_model, n_boot=250, rng=rng)
        # Transfer: correlation of per-solver score on B_rec with per-solver score on H0
        def per_solver_score(df, bench):
            return (df[df["benchmark"] == bench]
                    .groupby("solver")["correct"].mean())
        transfer = _spearman(per_solver_score(df_all, B_rec.name),
                             per_solver_score(df_all, "R0_human"))
        diversity = float(np.mean([np.std([p.style[i] for p in B_rec.problems])
                                   for i in range(STYLE_DIM)]))
        recursive_rounds.append({
            "arm": "recursive", "round": t, "gen_family": current_G.family.name,
            "gk_family": current_K.family.name, "n_items": len(B_rec),
            "delta_inf_did": did["delta_inf_did"],
            "delta_inf_did_matched": did_m["delta_inf_did_matched"],
            "fa_gamma": fa["gamma"], "fa_ci_low": fa["ci_low"], "fa_ci_high": fa["ci_high"],
            "transfer": transfer,
            "diversity": diversity,
            "pco": pco(B_rec, D_pub),
        })
        B_recursive_trace.append(B_rec)

        # Promote top in-family solver on B_rec to next round generator
        next_G = _top_in_family(df_rec, current_G.family.name, models_by_family)
        current_G = next_G
        current_K = models_by_family[current_G.family.name][-1]

        # ---- Baseline A: non-recursive resampling (fixed G0, K0) ----
        B_A = build_mixed_benchmark(g0, k0, n_items, rng, name=f"BLA_R{t}")
        df_A = evaluate_all(all_models, B_A, rng)
        df_all = pd.concat([df_all, df_A], ignore_index=True)
        did_A = delta_inf_did(df_all, B_A.name, "R0_human", g0.family.name)
        did_A_m = delta_inf_did_matched(df_all, B_A.name, "R0_human", g0.family.name, n_bins=4)
        fa_A = family_advantage_gamma(df_all, g0.family.name, B_A.name,
                                       ability_by_model, n_boot=200, rng=rng)
        transfer_A = _spearman(per_solver_score(df_all, B_A.name),
                               per_solver_score(df_all, "R0_human"))
        recursive_rounds.append({
            "arm": "baseline_A_nonrecursive", "round": t,
            "gen_family": g0.family.name, "gk_family": k0.family.name,
            "n_items": len(B_A),
            "delta_inf_did": did_A["delta_inf_did"],
            "delta_inf_did_matched": did_A_m["delta_inf_did_matched"],
            "fa_gamma": fa_A["gamma"], "fa_ci_low": fa_A["ci_low"], "fa_ci_high": fa_A["ci_high"],
            "transfer": transfer_A,
            "diversity": float(np.mean([np.std([p.style[i] for p in B_A.problems])
                                        for i in range(STYLE_DIM)])),
            "pco": pco(B_A, D_pub),
        })
        B_A_trace.append(B_A)

        # ---- Baseline B: randomized G, K each round, different families ----
        fam_pick = rb_rng.choice(range(len(families)), size=2, replace=False)
        g_rb = models_by_family[families[int(fam_pick[0])].name][0]
        k_rb = models_by_family[families[int(fam_pick[1])].name][-1]
        B_B = build_mixed_benchmark(g_rb, k_rb, n_items, rng, name=f"BLB_R{t}")
        df_B = evaluate_all(all_models, B_B, rng)
        df_all = pd.concat([df_all, df_B], ignore_index=True)
        did_B = delta_inf_did(df_all, B_B.name, "R0_human", g_rb.family.name)
        did_B_m = delta_inf_did_matched(df_all, B_B.name, "R0_human", g_rb.family.name, n_bins=4)
        fa_B = family_advantage_gamma(df_all, g_rb.family.name, B_B.name,
                                       ability_by_model, n_boot=200, rng=rng)
        transfer_B = _spearman(per_solver_score(df_all, B_B.name),
                               per_solver_score(df_all, "R0_human"))
        recursive_rounds.append({
            "arm": "baseline_B_randomized", "round": t,
            "gen_family": g_rb.family.name, "gk_family": k_rb.family.name,
            "n_items": len(B_B),
            "delta_inf_did": did_B["delta_inf_did"],
            "delta_inf_did_matched": did_B_m["delta_inf_did_matched"],
            "fa_gamma": fa_B["gamma"], "fa_ci_low": fa_B["ci_low"], "fa_ci_high": fa_B["ci_high"],
            "transfer": transfer_B,
            "diversity": float(np.mean([np.std([p.style[i] for p in B_B.problems])
                                        for i in range(STYLE_DIM)])),
            "pco": pco(B_B, D_pub),
        })
        B_B_trace.append(B_B)

        # ---- Baseline C: recursive but with human-anchor items mixed in ----
        B_C_core = build_mixed_benchmark(current_G, current_K, n_items, rng, name=f"BLC_R{t}_core")
        n_anchor = max(1, int(human_anchor_frac * n_items))
        anchor_items = H_pool.problems[(t - 1) * n_anchor : t * n_anchor]
        B_C_problems = B_C_core.problems[: n_items - n_anchor] + list(anchor_items)
        B_C = Benchmark(name=f"BLC_R{t}", problems=B_C_problems,
                        generator_family=current_G.family.name,
                        gatekeeper_family=current_K.family.name,
                        meta={"human_anchor_frac": human_anchor_frac})
        df_C = evaluate_all(all_models, B_C, rng)
        df_all = pd.concat([df_all, df_C], ignore_index=True)
        did_C = delta_inf_did(df_all, B_C.name, "R0_human", current_G.family.name)
        did_C_m = delta_inf_did_matched(df_all, B_C.name, "R0_human", current_G.family.name, n_bins=4)
        fa_C = family_advantage_gamma(df_all, current_G.family.name, B_C.name,
                                       ability_by_model, n_boot=200, rng=rng)
        transfer_C = _spearman(per_solver_score(df_all, B_C.name),
                               per_solver_score(df_all, "R0_human"))
        recursive_rounds.append({
            "arm": "baseline_C_human_anchor", "round": t,
            "gen_family": current_G.family.name, "gk_family": current_K.family.name,
            "n_items": len(B_C),
            "delta_inf_did": did_C["delta_inf_did"],
            "delta_inf_did_matched": did_C_m["delta_inf_did_matched"],
            "fa_gamma": fa_C["gamma"], "fa_ci_low": fa_C["ci_low"], "fa_ci_high": fa_C["ci_high"],
            "transfer": transfer_C,
            "diversity": float(np.mean([np.std([p.style[i] for p in B_C.problems])
                                        for i in range(STYLE_DIM)])),
            "pco": pco(B_C, D_pub),
        })
        B_C_trace.append(B_C)

        if verbose:
            rec_row = recursive_rounds[-4]  # recursive arm was 4 arms ago this round
            print(f"  R{t} rec: DiD_m={rec_row['delta_inf_did_matched']:+.3f} γ={rec_row['fa_gamma']:+.3f} "
                  f"transfer={rec_row['transfer']:+.3f}")

    return {"rounds": pd.DataFrame(recursive_rounds),
            "long_results": df_all,
            "benchmarks": {"recursive": B_recursive_trace, "A": B_A_trace,
                           "B": B_B_trace, "C": B_C_trace}}


# ============================================================
# Experiment: FDP mitigation pilot
# ============================================================
def run_fdp(
    families,
    models_by_family,
    all_models,
    ability_by_model,
    n_items: int = 80,
    rng: Optional[np.random.Generator] = None,
    verbose: bool = False,
) -> dict:
    """Compare three protocols:
        * Naive self-loop:           G,K same family; no safeguards.
        * FDP-Lite (D1 + D2):        G,K,S pairwise disjoint + ensemble K.
        * FDP-Full (D1-D4):          + PCO threshold + independence regularizer.
    """
    rng = rng or np.random.default_rng(0)
    F_A, F_B, F_C = families[0], families[1], families[2]
    g = models_by_family[F_A.name][0]
    k_same = models_by_family[F_A.name][-1]
    k_other_b = models_by_family[F_B.name][-1]
    k_other_c = models_by_family[F_C.name][-1]

    H0 = build_human_benchmark(n_items, rng, name="H0_fdp")
    D_pub = public_corpus(np.random.default_rng(23))
    df_all = evaluate_all(all_models, H0, rng)

    arms = []

    def eval_arm(arm_name: str, B: Benchmark, gen_fam: str):
        nonlocal df_all
        df = evaluate_all(all_models, B, rng)
        df_all = pd.concat([df_all, df], ignore_index=True)
        fa = family_advantage_gamma(df_all, gen_fam, B.name, ability_by_model,
                                     n_boot=300, rng=rng)
        did = delta_inf_did(df_all, B.name, "H0_fdp", gen_fam)
        did_m = delta_inf_did_matched(df_all, B.name, "H0_fdp", gen_fam, n_bins=4)
        pco_val = pco(B, D_pub)
        arms.append({
            "arm": arm_name,
            "n_items": len(B),
            "delta_inf_did": did["delta_inf_did"],
            "delta_inf_did_matched": did_m["delta_inf_did_matched"],
            "fa_gamma": fa["gamma"],
            "fa_ci_low": fa["ci_low"],
            "fa_ci_high": fa["ci_high"],
            "pco": pco_val,
        })
        if verbose:
            print(f"  [{arm_name}] γ={fa['gamma']:+.3f} [{fa['ci_low']:+.3f},{fa['ci_high']:+.3f}]  "
                  f"DiD_m={did_m['delta_inf_did_matched']:+.3f}  PCO={pco_val:.3f}")

    # Naive self-loop
    B_naive = build_mixed_benchmark(g, k_same, n_items, rng, name="naive_self_loop")
    eval_arm("naive_self_loop", B_naive, g.family.name)

    # FDP-Lite: ensemble K from disjoint families
    B_lite = build_mixed_benchmark(g, [k_other_b, k_other_c], n_items, rng, name="fdp_lite")
    eval_arm("fdp_lite", B_lite, g.family.name)

    # FDP-Full: + PCO threshold + independence regularizer (sigmoid reject)
    # "Independence regularizer": reject probabilistically when estimated family bias
    # (approximated by style_match to generator family) is high.
    tau = 0.35
    lam = 3.0
    pco_threshold = 0.78  # items whose nearest public similarity exceeds this are rejected
    gen_mu = g.family.style_mu

    def full_filter(p: Problem) -> bool:
        # PCO threshold
        S = p.style / (np.linalg.norm(p.style) + 1e-12)
        if float(np.max(S @ D_pub.T)) > pco_threshold:
            return False
        # Independence regularizer: reject with probability 1 - exp(-lam * max(0, style_match - tau))
        sm = float(np.dot(p.style, gen_mu))
        z = max(0.0, abs(sm) - tau)
        keep_p = math.exp(-lam * z)
        return rng.random() < keep_p

    B_full = build_mixed_benchmark(g, [k_other_b, k_other_c], n_items, rng,
                                   name="fdp_full", extra_filter=full_filter)
    eval_arm("fdp_full", B_full, g.family.name)

    return {"arms": pd.DataFrame(arms), "long_results": df_all}


# ============================================================
# Self-tests (sanity under planted effects)
# ============================================================
def _build_selftest_world(alpha: float, beta: float, seed: int,
                           n_models_per_family: int = 3):
    rng = np.random.default_rng(seed)
    # Use orthogonalized families so the FA signal is cleanly separable.
    families = Family.make_family_set(["F_A", "F_B", "F_C"], rng)
    models_by_family = {}
    for fam in families:
        lst = []
        for j in range(n_models_per_family):
            m = Model(model_id=f"{fam.name}-m{j}", family=fam,
                      ability=float(rng.normal(0, 0.5)),
                      alpha_solve=alpha, beta_gate=beta)
            lst.append(m)
        models_by_family[fam.name] = lst
    all_models = sum(models_by_family.values(), [])
    ability_by_model = {m.model_id: m.ability for m in all_models}
    return rng, families, models_by_family, all_models, ability_by_model


def run_selftest(verbose: bool = True) -> bool:
    """Construct worlds with / without planted bias, and assert that γ and
    Δ_inf^DiD move in the expected direction. We average across a few seeds to
    keep these checks robust given the small-n regression variance of γ.
    """
    ok = True
    seeds = [11, 12, 13]
    n_items = 120

    # --- No-bias world: γ should sit near 0 (small CI) ---
    nb_gammas = []
    nb_dids = []
    for s in seeds:
        rng, fams, mbf, am, ab = _build_selftest_world(
            alpha=0.0, beta=0.0, seed=s)
        out = run_m1_m4(fams, mbf, am, ab, n_items=n_items, rng=rng, verbose=False)
        row = out["per_condition"].set_index("condition").loc["M1_self_loop"]
        nb_gammas.append(row["fa_gamma"])
        nb_dids.append(row["delta_inf_did_matched"])
    g_nb = float(np.mean(nb_gammas))
    d_nb = float(np.mean(nb_dids))
    if verbose:
        print(f"[selftest] no-bias  (mean over {len(seeds)} seeds):  "
              f"γ = {g_nb:+.3f}  DiD_m = {d_nb:+.3f}")
    if abs(g_nb) > 0.1:
        print(f"  ✗ FAIL: mean γ too far from 0 in no-bias world ({g_nb:+.3f})")
        ok = False

    # --- Bias world: γ should be clearly positive and DiD_m > 0 ---
    b_gammas_m1, b_gammas_m4, b_dids = [], [], []
    for s in seeds:
        rng, fams, mbf, am, ab = _build_selftest_world(
            alpha=2.5, beta=3.0, seed=s + 100)
        out = run_m1_m4(fams, mbf, am, ab, n_items=n_items, rng=rng, verbose=False)
        r1 = out["per_condition"].set_index("condition").loc["M1_self_loop"]
        r4 = out["per_condition"].set_index("condition").loc["M4_independent"]
        b_gammas_m1.append(r1["fa_gamma"])
        b_gammas_m4.append(r4["fa_gamma"])
        b_dids.append(r1["delta_inf_did_matched"])
    g_m1 = float(np.mean(b_gammas_m1))
    g_m4 = float(np.mean(b_gammas_m4))
    d_m1 = float(np.mean(b_dids))
    if verbose:
        print(f"[selftest] bias     (mean over {len(seeds)} seeds):  "
              f"γ_M1 = {g_m1:+.3f}  γ_M4 = {g_m4:+.3f}  DiD_m_M1 = {d_m1:+.3f}")
    if g_m1 <= 0.1:
        print(f"  ✗ FAIL: mean γ_M1 should be clearly positive in bias world ({g_m1:+.3f})")
        ok = False
    if d_m1 <= 0.02:
        print(f"  ✗ FAIL: mean DiD_m_M1 should be positive in bias world ({d_m1:+.3f})")
        ok = False
    # Bias-world γ_M1 should be larger than no-bias γ (the key identification claim)
    if not (g_m1 > g_nb + 0.05):
        print(f"  ✗ FAIL: bias-world γ_M1 ({g_m1:+.3f}) not clearly above no-bias γ ({g_nb:+.3f})")
        ok = False

    # --- FDP should reduce γ vs naive under bias (averaged) ---
    naive_gammas, lite_gammas, full_gammas = [], [], []
    for s in seeds:
        rng, fams, mbf, am, ab = _build_selftest_world(
            alpha=2.5, beta=3.0, seed=s + 200)
        fdp = run_fdp(fams, mbf, am, ab, n_items=n_items, rng=rng, verbose=False)
        arms = fdp["arms"].set_index("arm")
        naive_gammas.append(arms.loc["naive_self_loop", "fa_gamma"])
        lite_gammas.append(arms.loc["fdp_lite", "fa_gamma"])
        full_gammas.append(arms.loc["fdp_full", "fa_gamma"])
    g_naive = float(np.mean(naive_gammas))
    g_lite = float(np.mean(lite_gammas))
    g_full = float(np.mean(full_gammas))
    if verbose:
        print(f"[selftest] FDP      (mean over {len(seeds)} seeds):  "
              f"γ_naive={g_naive:+.3f}  γ_lite={g_lite:+.3f}  γ_full={g_full:+.3f}")
    if not (g_lite < g_naive):
        print(f"  ✗ FAIL: FDP-Lite should reduce γ vs naive ({g_lite:+.3f} vs {g_naive:+.3f})")
        ok = False
    if not (g_full < g_naive):
        print(f"  ✗ FAIL: FDP-Full should reduce γ vs naive ({g_full:+.3f} vs {g_naive:+.3f})")
        ok = False

    if ok:
        print("[selftest] ALL PASSED")
    else:
        print("[selftest] FAILURES ABOVE")
    return ok


# ============================================================
# Reporting helpers
# ============================================================
def _print_section(title: str):
    bar = "=" * 72
    print(f"\n{bar}\n {title}\n{bar}")


def _print_table(df: pd.DataFrame, cols=None, floatfmt="{:+.3f}"):
    if df is None or df.empty:
        print("(empty)")
        return
    cols = cols or list(df.columns)
    widths = {}
    for c in cols:
        s = []
        for v in df[c]:
            if isinstance(v, float):
                s.append(floatfmt.format(v) if not math.isnan(v) else "nan")
            else:
                s.append(str(v))
        widths[c] = max(len(c), *(len(x) for x in s))
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for _, row in df.iterrows():
        parts = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                parts.append((floatfmt.format(v) if not math.isnan(v) else "nan").rjust(widths[c]))
            else:
                parts.append(str(v).ljust(widths[c]))
        print("  ".join(parts))


# ============================================================
# Full production run: multi-seed aggregation
# ============================================================
def run_full(
    n_items: int = 200,
    n_rounds: int = 4,
    n_seeds: int = 5,
    n_families: int = 3,
    models_per_family: int = 4,
    alpha: float = 2.0,
    beta: float = 2.5,
    alpha_nobias: float = 0.0,
    beta_nobias: float = 0.0,
    out_dir: str = "results",
    verbose: bool = True,
) -> dict:
    """Full multi-seed production run, two scenarios (bias / no-bias) across all
    three experiments. Writes per-run rows and an aggregated summary to out_dir/.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    scenarios = {
        "bias":     dict(alpha=alpha,        beta=beta),
        "no_bias":  dict(alpha=alpha_nobias, beta=beta_nobias),
    }

    m1m4_rows, rec_rows, fdp_rows = [], [], []

    for scen_name, scen in scenarios.items():
        for si, seed in enumerate(range(1001, 1001 + n_seeds)):
            t_s = time.time()
            rng, families, mbf, all_models, ability = build_world(
                n_families=n_families, models_per_family=models_per_family, seed=seed)
            for fam in families:
                for i, m in enumerate(mbf[fam.name]):
                    mbf[fam.name][i] = dataclasses.replace(
                        m, alpha_solve=scen["alpha"], beta_gate=scen["beta"])
            all_models = sum(mbf.values(), [])
            ability = {m.model_id: m.ability for m in all_models}

            out = run_m1_m4(families, mbf, all_models, ability,
                            n_items=n_items, rng=rng, verbose=False)
            for _, r in out["per_condition"].iterrows():
                rec = dict(r); rec["scenario"] = scen_name; rec["seed"] = seed
                m1m4_rows.append(rec)

            rng2 = np.random.default_rng(seed + 10_000)
            out = run_recursive(families, mbf, all_models, ability,
                                n_items=n_items, n_rounds=n_rounds,
                                rng=rng2, verbose=False)
            for _, r in out["rounds"].iterrows():
                rec = dict(r); rec["scenario"] = scen_name; rec["seed"] = seed
                rec_rows.append(rec)

            rng3 = np.random.default_rng(seed + 20_000)
            out = run_fdp(families, mbf, all_models, ability,
                          n_items=n_items, rng=rng3, verbose=False)
            for _, r in out["arms"].iterrows():
                rec = dict(r); rec["scenario"] = scen_name; rec["seed"] = seed
                fdp_rows.append(rec)

            if verbose:
                print(f"  [{scen_name}] seed={seed} ({si+1}/{n_seeds}) "
                      f"done in {time.time() - t_s:.1f}s", flush=True)

    df_m = pd.DataFrame(m1m4_rows)
    df_r = pd.DataFrame(rec_rows)
    df_f = pd.DataFrame(fdp_rows)

    def agg(df, group_cols, val_cols):
        out = []
        for key, sub in df.groupby(group_cols):
            row = {c: v for c, v in zip(group_cols,
                                         key if isinstance(key, tuple) else (key,))}
            row["n"] = len(sub)
            for v in val_cols:
                if v in sub.columns:
                    vals = pd.to_numeric(sub[v], errors="coerce").dropna()
                    row[f"{v}_mean"] = float(vals.mean()) if len(vals) else float("nan")
                    row[f"{v}_std"]  = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                    if len(vals) > 1:
                        se = vals.std(ddof=1) / math.sqrt(len(vals))
                        row[f"{v}_ci_low"]  = float(vals.mean() - 1.96 * se)
                        row[f"{v}_ci_high"] = float(vals.mean() + 1.96 * se)
                    else:
                        row[f"{v}_ci_low"]  = float("nan")
                        row[f"{v}_ci_high"] = float("nan")
            out.append(row)
        return pd.DataFrame(out)

    val_cols_m = ["delta_inf_did", "delta_inf_did_matched", "fa_gamma",
                  "ss_mean", "pco"]
    val_cols_r = ["delta_inf_did", "delta_inf_did_matched", "fa_gamma",
                  "transfer", "diversity", "pco"]
    val_cols_f = ["delta_inf_did", "delta_inf_did_matched", "fa_gamma", "pco"]

    agg_m = agg(df_m, ["scenario", "condition"], val_cols_m)
    agg_r = agg(df_r, ["scenario", "arm", "round"], val_cols_r)
    agg_f = agg(df_f, ["scenario", "arm"], val_cols_f)

    df_m.to_csv(os.path.join(out_dir, "m1m4_runs.csv"), index=False)
    df_r.to_csv(os.path.join(out_dir, "recursive_runs.csv"), index=False)
    df_f.to_csv(os.path.join(out_dir, "fdp_runs.csv"), index=False)
    agg_m.to_csv(os.path.join(out_dir, "m1m4_agg.csv"), index=False)
    agg_r.to_csv(os.path.join(out_dir, "recursive_agg.csv"), index=False)
    agg_f.to_csv(os.path.join(out_dir, "fdp_agg.csv"), index=False)

    import json
    meta_out = {
        "n_seeds": n_seeds, "n_items": n_items, "n_rounds": n_rounds,
        "n_families": n_families, "models_per_family": models_per_family,
        "alpha": alpha, "beta": beta,
        "alpha_nobias": alpha_nobias, "beta_nobias": beta_nobias,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta_out, fh, indent=2)

    if verbose:
        print(f"\n[full] wrote 6 CSVs to {out_dir}/")
        _print_section("M1-M4 aggregated")
        _print_table(agg_m.sort_values(["scenario", "condition"]),
                     cols=["scenario", "condition", "n", "fa_gamma_mean",
                           "fa_gamma_ci_low", "fa_gamma_ci_high",
                           "delta_inf_did_matched_mean", "ss_mean_mean", "pco_mean"])
        _print_section("Recursive aggregated")
        _print_table(agg_r.sort_values(["scenario", "arm", "round"]),
                     cols=["scenario", "arm", "round", "n",
                           "fa_gamma_mean", "delta_inf_did_matched_mean",
                           "transfer_mean", "diversity_mean", "pco_mean"])
        _print_section("FDP aggregated")
        _print_table(agg_f.sort_values(["scenario", "arm"]),
                     cols=["scenario", "arm", "n", "fa_gamma_mean",
                           "fa_gamma_ci_low", "fa_gamma_ci_high",
                           "delta_inf_did_matched_mean", "pco_mean"])

    return {"m1m4": df_m, "recursive": df_r, "fdp": df_f,
            "m1m4_agg": agg_m, "recursive_agg": agg_r, "fdp_agg": agg_f}


# ============================================================
# CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="Bench-of-Benchmarks prototype")
    ap.add_argument("mode", choices=["smoke", "m1234", "recursive", "fdp", "all",
                                     "selftest", "full"])
    ap.add_argument("--n-items", type=int, default=60, help="problems per benchmark")
    ap.add_argument("--n-rounds", type=int, default=3, help="recursive rounds")
    ap.add_argument("--n-seeds", type=int, default=5, help="seeds for full mode")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-families", type=int, default=3)
    ap.add_argument("--models-per-family", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=1.4, help="solver self-preference")
    ap.add_argument("--beta", type=float, default=1.8, help="gatekeeper collusion")
    ap.add_argument("--out-dir", type=str, default="results",
                    help="output directory for full mode")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    verbose = not args.quiet
    t0 = time.time()

    if args.mode == "selftest":
        ok = run_selftest(verbose=True)
        sys.exit(0 if ok else 1)

    if args.mode == "full":
        run_full(n_items=args.n_items, n_rounds=args.n_rounds,
                 n_seeds=args.n_seeds, n_families=args.n_families,
                 models_per_family=args.models_per_family,
                 alpha=args.alpha, beta=args.beta,
                 out_dir=args.out_dir, verbose=verbose)
        print(f"\n[done] elapsed {time.time() - t0:.2f}s")
        return

    rng, families, models_by_family, all_models, ability_by_model = build_world(
        n_families=args.n_families, models_per_family=args.models_per_family,
        seed=args.seed)
    for fam in families:
        for i, m in enumerate(models_by_family[fam.name]):
            models_by_family[fam.name][i] = dataclasses.replace(
                m, alpha_solve=args.alpha, beta_gate=args.beta)
    all_models = sum(models_by_family.values(), [])
    ability_by_model = {m.model_id: m.ability for m in all_models}

    if verbose:
        print(f"World: {len(families)} families x {args.models_per_family} models  "
              f"(alpha={args.alpha}, beta={args.beta}, seed={args.seed})")

    ran = {}
    if args.mode in ("smoke", "m1234", "all"):
        _print_section("M1-M4 + H0 baseline")
        out = run_m1_m4(families, models_by_family, all_models, ability_by_model,
                        n_items=args.n_items, rng=rng, verbose=verbose)
        ran["m1234"] = out
        _print_table(out["per_condition"],
                     cols=["condition", "generator_family", "gatekeeper_family", "n_items",
                           "delta_inf_did", "delta_inf_did_matched", "fa_gamma",
                           "fa_ci_low", "fa_ci_high", "ss_mean", "pco"])

    if args.mode in ("recursive", "all"):
        _print_section("Recursive Benchmark Collapse case study")
        out = run_recursive(families, models_by_family, all_models, ability_by_model,
                            n_items=args.n_items, n_rounds=args.n_rounds,
                            rng=rng, verbose=verbose)
        ran["recursive"] = out
        df = out["rounds"].copy().sort_values(["arm", "round"])
        _print_table(df,
                     cols=["arm", "round", "gen_family", "gk_family",
                           "delta_inf_did_matched", "fa_gamma",
                           "transfer", "diversity", "pco"])

    if args.mode in ("fdp", "all"):
        _print_section("FDP mitigation pilot")
        out = run_fdp(families, models_by_family, all_models, ability_by_model,
                      n_items=args.n_items, rng=rng, verbose=verbose)
        ran["fdp"] = out
        _print_table(out["arms"],
                     cols=["arm", "n_items", "delta_inf_did_matched",
                           "fa_gamma", "fa_ci_low", "fa_ci_high", "pco"])

    if args.mode == "smoke":
        _print_section("Smoke: recursive (short)")
        out = run_recursive(families, models_by_family, all_models, ability_by_model,
                            n_items=max(40, args.n_items // 2), n_rounds=2,
                            rng=rng, verbose=verbose)
        ran["recursive"] = out
        _print_table(out["rounds"].sort_values(["arm", "round"]),
                     cols=["arm", "round", "delta_inf_did_matched", "fa_gamma",
                           "transfer", "pco"])
        _print_section("Smoke: FDP (short)")
        out = run_fdp(families, models_by_family, all_models, ability_by_model,
                      n_items=max(40, args.n_items // 2), rng=rng, verbose=verbose)
        ran["fdp"] = out
        _print_table(out["arms"],
                     cols=["arm", "n_items", "delta_inf_did_matched",
                           "fa_gamma", "fa_ci_low", "fa_ci_high", "pco"])

    if verbose:
        print(f"\n[done] elapsed {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
