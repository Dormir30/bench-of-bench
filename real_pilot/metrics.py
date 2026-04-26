"""Ranking-reversal metrics.

Given a long-form DataFrame of solver outcomes with columns
    [benchmark, solver_family, solver, correct, ...]
we compute per-benchmark solver leaderboards and a battery of ranking
similarity metrics against a reference leaderboard (the human anchor H0).

The metrics implement the observables used in the v3 paper:
    Kendall τ   — rank correlation (±1)
    winner flip — whether argmax differs from H0
    top-k overlap — |topk(B) ∩ topk(H0)| / k
    same-family flip — fraction of benchmarks whose winner is of the
                       generator's own family (|F_A| chance under the null)

We also compute FA residual (a lightweight stand-in for the
family-advantage γ in the theory section): the mean
accuracy of solver family = generator family MINUS the mean accuracy
of all other solver families, on the same benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .conditions import arm_of, generator_of


# ---------------------------------------------------------------------------
# Leaderboards
# ---------------------------------------------------------------------------
def leaderboard(df: pd.DataFrame, benchmark: str,
                by: str = "solver") -> pd.Series:
    """Return mean accuracy per solver on one benchmark, sorted high→low."""
    sub = df[df["benchmark"] == benchmark]
    return sub.groupby(by)["correct"].mean().sort_values(ascending=False)


def leaderboard_by_family(df: pd.DataFrame, benchmark: str) -> pd.Series:
    return leaderboard(df, benchmark, by="solver_family")


# ---------------------------------------------------------------------------
# Ranking similarity
# ---------------------------------------------------------------------------
def _align_keys(a: pd.Series, b: pd.Series) -> Tuple[pd.Series, pd.Series]:
    common = sorted(set(a.index) & set(b.index))
    return a.loc[common], b.loc[common]


def kendall_tau(a: pd.Series, b: pd.Series) -> float:
    """Kendall rank correlation between two Series indexed by solver."""
    from scipy.stats import kendalltau
    a2, b2 = _align_keys(a, b)
    if len(a2) < 2:
        return np.nan
    tau, _ = kendalltau(a2.values, b2.values)
    return float(tau) if tau is not None else np.nan


def spearman_rho(a: pd.Series, b: pd.Series) -> float:
    from scipy.stats import spearmanr
    a2, b2 = _align_keys(a, b)
    if len(a2) < 2:
        return np.nan
    rho, _ = spearmanr(a2.values, b2.values)
    return float(rho) if rho is not None else np.nan


def winner_flip(a: pd.Series, b: pd.Series) -> int:
    """1 if argmax differs, else 0."""
    a2, b2 = _align_keys(a, b)
    if a2.empty:
        return 0
    return int(a2.idxmax() != b2.idxmax())


def topk_overlap(a: pd.Series, b: pd.Series, k: int = 3) -> float:
    a2, b2 = _align_keys(a, b)
    if a2.empty:
        return np.nan
    k = min(k, len(a2))
    return len(set(a2.head(k).index) & set(b2.head(k).index)) / k


# ---------------------------------------------------------------------------
# Family-level metrics
# ---------------------------------------------------------------------------
def same_family_winner(df: pd.DataFrame, benchmark: str,
                       generator_family: str) -> int:
    """1 if the winning solver is in the generator's own family."""
    lb = leaderboard(df, benchmark, by="solver")
    if lb.empty:
        return 0
    top = lb.idxmax()
    fam = df[df["solver"] == top]["solver_family"].iloc[0]
    return int(fam == generator_family)


def fa_residual(df: pd.DataFrame, benchmark: str,
                generator_family: str) -> float:
    """Family-advantage residual:
       mean accuracy of generator-family solvers
       − mean accuracy of non-generator-family solvers.
    """
    sub = df[df["benchmark"] == benchmark]
    own = sub[sub["solver_family"] == generator_family]["correct"].mean()
    oth = sub[sub["solver_family"] != generator_family]["correct"].mean()
    if np.isnan(own) or np.isnan(oth):
        return np.nan
    return float(own - oth)


# ---------------------------------------------------------------------------
# Full pilot summary
# ---------------------------------------------------------------------------
@dataclass
class RankingRow:
    benchmark: str
    arm: str
    generator_family: Optional[str]
    tau_vs_H0: float
    rho_vs_H0: float
    winner_flip_vs_H0: int
    top3_overlap_vs_H0: float
    same_family_winner: int
    fa_residual: float
    n_problems: int

    def as_dict(self) -> dict:
        return self.__dict__


def summarize(df: pd.DataFrame,
              anchor_name: str) -> pd.DataFrame:
    """Build a per-benchmark summary table with ranking metrics vs the anchor."""
    if anchor_name not in df["benchmark"].unique():
        raise KeyError(f"anchor '{anchor_name}' not in df['benchmark']")

    lb_h0 = leaderboard(df, anchor_name, by="solver")

    rows: List[RankingRow] = []
    for name in sorted(df["benchmark"].unique()):
        arm = arm_of(name)
        gen = generator_of(name)
        lb = leaderboard(df, name, by="solver")
        n = df[df["benchmark"] == name]["pid"].nunique()
        sfw = same_family_winner(df, name, gen) if gen and gen != "human" else 0
        fa = fa_residual(df, name, gen) if gen and gen != "human" else np.nan
        rows.append(RankingRow(
            benchmark=name, arm=arm, generator_family=gen,
            tau_vs_H0=kendall_tau(lb, lb_h0),
            rho_vs_H0=spearman_rho(lb, lb_h0),
            winner_flip_vs_H0=winner_flip(lb, lb_h0),
            top3_overlap_vs_H0=topk_overlap(lb, lb_h0, k=3),
            same_family_winner=sfw,
            fa_residual=fa if fa is not None else np.nan,
            n_problems=n,
        ))
    return pd.DataFrame([r.as_dict() for r in rows])


def aggregate_by_arm(summary: pd.DataFrame) -> pd.DataFrame:
    """Mean of each ranking metric within each arm (self/cross/anchor/H0)."""
    agg = summary.groupby("arm").agg(
        tau_vs_H0=("tau_vs_H0", "mean"),
        rho_vs_H0=("rho_vs_H0", "mean"),
        winner_flip=("winner_flip_vs_H0", "mean"),
        top3_overlap=("top3_overlap_vs_H0", "mean"),
        same_family_winner=("same_family_winner", "mean"),
        fa_residual=("fa_residual", "mean"),
        n_benchmarks=("benchmark", "count"),
    )
    return agg.reset_index()
