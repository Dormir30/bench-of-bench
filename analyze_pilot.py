"""Analyze a real-LLM pilot run and produce plots + a short text report.

Inputs (default location):
    results/real_pilot/pilot_long.csv        (solver outcomes)
    results/real_pilot/ranking_summary.csv   (per-benchmark ranking metrics)
    results/real_pilot/ranking_agg.csv       (per-arm averages)

Outputs:
    results/real_pilot/plots/*.png
    results/real_pilot/report.md

Usage:
    python analyze_pilot.py --in-dir results/real_pilot
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def plot_tau_by_arm(summary: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    arms = ["human_anchor", "self_loop", "cross_family", "anchor_mixed"]
    data = [summary[summary["arm"] == a]["tau_vs_H0"].dropna().values for a in arms]
    ax.boxplot(data, labels=arms, showmeans=True)
    ax.axhline(1.0, color="gray", lw=0.5, ls="--")
    ax.set_ylabel("Kendall τ vs H0 (solver leaderboard)")
    ax.set_title("Ranking reversal by benchmark-construction arm")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_winner_flip(summary: pd.DataFrame, out: Path) -> Path:
    agg = summary.groupby("arm")["winner_flip_vs_H0"].mean().reindex(
        ["human_anchor", "self_loop", "cross_family", "anchor_mixed"]
    )
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(agg.index, agg.values * 100)
    ax.set_ylabel("Winner flip rate (%)")
    ax.set_title("Fraction of benchmarks with a different argmax than H0")
    for i, v in enumerate(agg.values):
        ax.text(i, v * 100 + 1, f"{v*100:.0f}%", ha="center")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_same_family(summary: pd.DataFrame, out: Path) -> Path:
    sub = summary[summary["arm"].isin(["self_loop", "cross_family", "anchor_mixed"])]
    agg = sub.groupby("arm")["same_family_winner"].mean().reindex(
        ["self_loop", "cross_family", "anchor_mixed"]
    )
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(agg.index, agg.values * 100, color="C3")
    ax.axhline(33.33, color="black", lw=0.8, ls="--",
               label="Chance (|F|=3)")
    ax.set_ylabel("Same-family winner rate (%)")
    ax.set_title("Does the generator's family also win as a solver?")
    ax.legend()
    for i, v in enumerate(agg.values):
        ax.text(i, v * 100 + 1, f"{v*100:.0f}%", ha="center")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_fa_residual(summary: pd.DataFrame, out: Path) -> Path:
    sub = summary.dropna(subset=["fa_residual"])
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    arms = ["self_loop", "cross_family", "anchor_mixed"]
    data = [sub[sub["arm"] == a]["fa_residual"].values for a in arms]
    ax.boxplot(data, labels=arms, showmeans=True)
    ax.axhline(0.0, color="gray", lw=0.5, ls="--")
    ax.set_ylabel("FA residual  (own-family − other-family accuracy)")
    ax.set_title("Family-advantage residual by arm")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _fmt(x, pct=False):
    if pd.isna(x):
        return "—"
    if pct:
        return f"{x*100:.1f}%"
    return f"{x:+.3f}"


def write_report(long_df: pd.DataFrame,
                 summary: pd.DataFrame,
                 agg: pd.DataFrame,
                 out: Path) -> Path:
    n_benchmarks = summary.shape[0]
    n_rows = len(long_df)
    n_solvers = long_df["solver"].nunique()
    n_problems = long_df["pid"].nunique()

    lines = []
    lines.append("# Real-LLM pilot — ranking reversal report\n")
    lines.append(f"- rows (solver × problem): **{n_rows}**")
    lines.append(f"- benchmarks: **{n_benchmarks}**")
    lines.append(f"- solvers: **{n_solvers}**")
    lines.append(f"- unique problems: **{n_problems}**\n")

    lines.append("## Aggregate ranking metrics by arm\n")
    lines.append("| arm | τ vs H0 | winner flip | top-3 overlap | same-family winner | FA residual | n |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in agg.iterrows():
        lines.append(
            f"| {r['arm']} "
            f"| {_fmt(r['tau_vs_H0'])} "
            f"| {_fmt(r['winner_flip'], pct=True)} "
            f"| {_fmt(r['top3_overlap'], pct=True)} "
            f"| {_fmt(r['same_family_winner'], pct=True)} "
            f"| {_fmt(r['fa_residual'])} "
            f"| {int(r['n_benchmarks'])} |"
        )
    lines.append("")

    # Interpretation cues keyed to the v3 paper's hypotheses.
    lines.append("## Hypothesis read-out\n")

    def _arm(a):
        row = agg[agg["arm"] == a]
        return None if row.empty else row.iloc[0]

    self_row = _arm("self_loop")
    cross_row = _arm("cross_family")
    mix_row = _arm("anchor_mixed")
    anchor_row = _arm("human_anchor")

    if self_row is not None and anchor_row is not None:
        lines.append(
            f"- **H1 (self-loop reverses rankings):** self-loop τ = "
            f"{_fmt(self_row['tau_vs_H0'])} vs H0 τ (self) = {_fmt(anchor_row['tau_vs_H0'])}. "
            f"Self-loop winner-flip = {_fmt(self_row['winner_flip'], pct=True)}.")

    if self_row is not None and cross_row is not None:
        delta = cross_row["tau_vs_H0"] - self_row["tau_vs_H0"]
        lines.append(
            f"- **H2 (FDP-Lite narrows the gap):** τ(cross) − τ(self) = "
            f"{_fmt(delta)}. Expected sign: positive.")

    if self_row is not None and mix_row is not None:
        delta = mix_row["tau_vs_H0"] - self_row["tau_vs_H0"]
        lines.append(
            f"- **H3 (anchor mixing narrows the gap):** τ(anchor-mixed) − τ(self) = "
            f"{_fmt(delta)}. λ = 0.30.")

    if self_row is not None:
        lines.append(
            f"- **H4 (same-family win > chance):** self-loop same-family winner = "
            f"{_fmt(self_row['same_family_winner'], pct=True)} "
            f"(chance ≈ 33% for |F|=3).")

    lines.append("\n## Per-benchmark detail\n")
    lines.append("| benchmark | arm | generator | τ | winner_flip | top-3 | same-fam | FA_res | n |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['benchmark']} | {r['arm']} | {r['generator_family']} "
            f"| {_fmt(r['tau_vs_H0'])} | {int(r['winner_flip_vs_H0'])} "
            f"| {_fmt(r['top3_overlap_vs_H0'], pct=True)} "
            f"| {int(r['same_family_winner'])} "
            f"| {_fmt(r['fa_residual'])} | {int(r['n_problems'])} |"
        )

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="results/real_pilot")
    args = ap.parse_args()

    d = Path(args.in_dir)
    long_df = pd.read_csv(d / "pilot_long.csv")
    summary = pd.read_csv(d / "ranking_summary.csv")
    agg = pd.read_csv(d / "ranking_agg.csv")

    plots = d / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    plot_tau_by_arm(summary, plots / "tau_by_arm.png")
    plot_winner_flip(summary, plots / "winner_flip.png")
    plot_same_family(summary, plots / "same_family.png")
    plot_fa_residual(summary, plots / "fa_residual.png")

    report = write_report(long_df, summary, agg, d / "report.md")
    print(f"[analyze] plots → {plots}/")
    print(f"[analyze] report → {report}")


if __name__ == "__main__":
    main()
