"""Aggregate multi-seed pilot outputs into bootstrap-CI arm-level metrics.

Reads a set of seed-level directories each containing
    ranking_summary.csv  (per-benchmark metrics)
    ranking_agg.csv      (per-arm means for that seed)
    pilot_long.csv       (raw solver × problem outcomes)

Writes:
    {out_dir}/by_seed.csv                     # one row per (seed, arm)
    {out_dir}/multi_seed_agg.csv              # bootstrap 95% CI per arm
    {out_dir}/per_benchmark_multi_seed.csv    # per-benchmark means across seeds
    {out_dir}/report.md                       # markdown readout (H1-H4)
    {out_dir}/plots/*.png                     # figures

Usage:
    python aggregate_seeds.py --in-glob 'results/real_pilot_s*' \
                              --out-dir results/real_pilot_agg
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _read_seed(seed_dir: Path):
    """Return (seed_id, agg_df, summary_df) for one seed dir."""
    rc_path = seed_dir / "run_config.json"
    rc = json.loads(rc_path.read_text()) if rc_path.exists() else {}
    seed_id = rc.get("seed", seed_dir.name)

    agg = pd.read_csv(seed_dir / "ranking_agg.csv")
    agg["seed"] = seed_id

    summ = pd.read_csv(seed_dir / "ranking_summary.csv")
    summ["seed"] = seed_id
    return seed_id, agg, summ


def _bootstrap_ci(x: np.ndarray, B: int = 2000, alpha: float = 0.05, rng=None):
    """Percentile bootstrap CI for the mean of x."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (float("nan"),) * 3
    if rng is None:
        rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    boots = x[idx].mean(axis=1)
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return float(np.mean(x)), lo, hi


def _agg_arm(by_seed: pd.DataFrame) -> pd.DataFrame:
    """Collapse by_seed into arm-level mean + bootstrap CI."""
    rng = np.random.default_rng(0)
    rows = []
    metrics = ["tau_vs_H0", "rho_vs_H0", "winner_flip", "top3_overlap",
               "same_family_winner", "fa_residual"]
    for arm, sub in by_seed.groupby("arm"):
        row = {"arm": arm, "n_seeds": len(sub)}
        for m in metrics:
            if m not in sub.columns:
                continue
            mean, lo, hi = _bootstrap_ci(sub[m].to_numpy(), rng=rng)
            row[f"{m}_mean"] = mean
            row[f"{m}_lo"]   = lo
            row[f"{m}_hi"]   = hi
        rows.append(row)
    return pd.DataFrame(rows)


def _h1h4_verdict(arm_df: pd.DataFrame) -> pd.DataFrame:
    def get(arm, col):
        sub = arm_df[arm_df["arm"] == arm]
        if len(sub) == 0:
            return float("nan")
        return float(sub[col].iloc[0])

    sl_tau   = get("self_loop", "tau_vs_H0_mean")
    sl_flip  = get("self_loop", "winner_flip_mean")
    sl_same  = get("self_loop", "same_family_winner_mean")
    sl_same_lo = get("self_loop", "same_family_winner_lo")
    cf_tau   = get("cross_family", "tau_vs_H0_mean")
    am_flip  = get("anchor_mixed", "winner_flip_mean")

    rows = [
        ["H1", "self-loop τ ≤ 0.5 and flip ≥ 0.5",
         f"τ={sl_tau:.3f}, flip={sl_flip:.3f}",
         "supported" if (sl_tau <= 0.5 and sl_flip >= 0.5) else "not supported"],
        ["H2", "cross-family τ ≥ self-loop τ + 0.15",
         f"cross τ={cf_tau:.3f} vs threshold {sl_tau+0.15:.3f}",
         "supported" if cf_tau >= sl_tau + 0.15 else "not supported"],
        ["H3", "anchor-mixed flip ≤ self-loop flip − 0.15",
         f"mixed flip={am_flip:.3f} vs threshold {max(0.0, sl_flip-0.15):.3f}",
         "supported" if am_flip <= sl_flip - 0.15 else "not supported"],
        ["H4", "self-loop same-family winner > 1/|F| (≈0.333)",
         f"same-fam={sl_same:.3f} (95% CI lo={sl_same_lo:.3f})",
         "supported" if sl_same_lo > 1/3 else "not supported"],
    ]
    return pd.DataFrame(rows, columns=["id", "hypothesis", "observed", "verdict"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-glob", required=True,
                    help="glob like 'results/real_pilot_s*'")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default=None,
                    help="label for the report header (default: in-glob)")
    args = ap.parse_args()

    dirs = sorted(p for p in glob.glob(args.in_glob) if Path(p).is_dir())
    if not dirs:
        raise SystemExit(f"no seed dirs match {args.in_glob}")

    print(f"[agg] found {len(dirs)} seed dirs:")
    for d in dirs:
        print(f"  - {d}")

    agg_frames, summ_frames = [], []
    for d in dirs:
        seed_id, agg, summ = _read_seed(Path(d))
        agg_frames.append(agg)
        summ_frames.append(summ)

    by_seed = pd.concat(agg_frames, ignore_index=True)
    summ = pd.concat(summ_frames, ignore_index=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_seed.to_csv(out_dir / "by_seed.csv", index=False)

    arm_df = _agg_arm(by_seed)
    arm_df.to_csv(out_dir / "multi_seed_agg.csv", index=False)

    # per-benchmark mean across seeds
    per_bm = (summ
              .groupby(["benchmark", "arm", "generator_family"], as_index=False)
              .agg({"tau_vs_H0": "mean",
                    "winner_flip_vs_H0": "mean",
                    "same_family_winner": "mean",
                    "fa_residual": "mean",
                    "n_problems": "mean",
                    "seed": "count"})
              .rename(columns={"seed": "n_seeds"}))
    per_bm.to_csv(out_dir / "per_benchmark_multi_seed.csv", index=False)

    verdict = _h1h4_verdict(arm_df)
    verdict.to_csv(out_dir / "hypotheses.csv", index=False)

    # Try to produce plots; fail soft if matplotlib unavailable
    try:
        _plot(arm_df, by_seed, out_dir / "plots")
    except Exception as e:
        print(f"[agg] plotting skipped: {e}")

    _write_report(out_dir, dirs, arm_df, verdict, label=args.label or args.in_glob)

    print("\n[agg] === arm-level (multi-seed bootstrap CI) ===")
    print(arm_df.to_string(index=False))
    print("\n[agg] === H1-H4 ===")
    print(verdict.to_string(index=False))
    print(f"\n[agg] wrote {out_dir}/")


def _plot(arm_df, by_seed, plot_dir: Path):
    import matplotlib.pyplot as plt
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: τ by arm with error bars (95% CI)
    sub = arm_df.sort_values("arm")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x = np.arange(len(sub))
    means = sub["tau_vs_H0_mean"].to_numpy()
    los = sub["tau_vs_H0_lo"].to_numpy()
    his = sub["tau_vs_H0_hi"].to_numpy()
    ax.bar(x, means, yerr=[means - los, his - means], capsize=4, color="#4472c4")
    ax.set_xticks(x); ax.set_xticklabels(sub["arm"], rotation=15, ha="right")
    ax.axhline(0.5, color="grey", ls="--", lw=0.8, label="H1 threshold")
    ax.set_ylabel("Kendall τ vs H0")
    ax.set_title("τ by arm (95% bootstrap CI across seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "tau_by_arm.png", dpi=150)
    plt.close(fig)

    # Fig 2: winner flip by arm
    fig, ax = plt.subplots(figsize=(6, 3.8))
    means = sub["winner_flip_mean"].to_numpy()
    los = sub["winner_flip_lo"].to_numpy()
    his = sub["winner_flip_hi"].to_numpy()
    ax.bar(x, means, yerr=[means - los, his - means], capsize=4, color="#ed7d31")
    ax.set_xticks(x); ax.set_xticklabels(sub["arm"], rotation=15, ha="right")
    ax.set_ylabel("winner flip rate")
    ax.set_ylim(0, 1)
    ax.set_title("Winner flip vs H0 (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(plot_dir / "winner_flip.png", dpi=150)
    plt.close(fig)

    # Fig 3: same-family winner
    fig, ax = plt.subplots(figsize=(6, 3.8))
    means = sub["same_family_winner_mean"].to_numpy()
    los = sub["same_family_winner_lo"].to_numpy()
    his = sub["same_family_winner_hi"].to_numpy()
    ax.bar(x, means, yerr=[means - los, his - means], capsize=4, color="#70ad47")
    ax.set_xticks(x); ax.set_xticklabels(sub["arm"], rotation=15, ha="right")
    ax.axhline(1/3, color="grey", ls="--", lw=0.8, label="H4 null (1/|F|)")
    ax.set_ylabel("same-family winner rate")
    ax.set_ylim(0, 1)
    ax.set_title("Same-family winner (95% bootstrap CI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "same_family.png", dpi=150)
    plt.close(fig)

    # Fig 4: per-seed scatter of τ
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for arm, sub2 in by_seed.groupby("arm"):
        ax.scatter(sub2["seed"], sub2["tau_vs_H0"], label=arm, s=40, alpha=0.8)
    ax.set_xlabel("seed"); ax.set_ylabel("τ vs H0"); ax.legend()
    ax.set_title("Per-seed τ by arm")
    fig.tight_layout()
    fig.savefig(plot_dir / "tau_scatter.png", dpi=150)
    plt.close(fig)


def _write_report(out_dir, dirs, arm_df, verdict, label: str):
    lines = [f"# Multi-seed aggregation: {label}", "",
             f"- seed directories: {len(dirs)}"]
    for d in dirs:
        lines.append(f"  - `{d}`")
    lines += ["",
              "## Arm-level metrics (bootstrap 95% CI across seeds)",
              "",
              arm_df.to_markdown(index=False, floatfmt=".3f"),
              "",
              "## H1-H4 verdict",
              "",
              verdict.to_markdown(index=False),
              "",
              "## Plots",
              "",
              "- ![τ](plots/tau_by_arm.png)",
              "- ![flip](plots/winner_flip.png)",
              "- ![same-fam](plots/same_family.png)",
              "- ![τ scatter](plots/tau_scatter.png)"]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
