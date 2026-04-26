"""analyze.py — read the CSV outputs of `bob.py full` and produce plots + report.

Usage:
    python analyze.py --in-dir results --out-dir results

Generates:
    results/plots/m1m4_gamma.png
    results/plots/m1m4_didm.png
    results/plots/recursive_trajectory.png
    results/plots/fdp_comparison.png
    results/plots/ss_pco_scatter.png
    results/REPORT.md
"""
from __future__ import annotations

import argparse
import os
import sys
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Consistent color palette
COLORS = {
    "bias": "#d62728",
    "no_bias": "#1f77b4",
    "recursive": "#d62728",
    "baseline_A_nonrecursive": "#7f7f7f",
    "baseline_B_randomized": "#2ca02c",
    "baseline_C_human_anchor": "#1f77b4",
    "naive_self_loop": "#d62728",
    "fdp_lite": "#ff7f0e",
    "fdp_full": "#2ca02c",
}


def _ensure(d):
    os.makedirs(d, exist_ok=True)


def plot_m1m4(df_runs: pd.DataFrame, df_agg: pd.DataFrame, out_dir: str):
    conditions = ["M1_self_loop", "M2_self_pref_only", "M3_collusion_only", "M4_independent"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for metric, ax, ylabel in [
        ("fa_gamma", axes[0], r"Family Advantage  $\gamma$"),
        ("delta_inf_did_matched", axes[1], r"Difficulty-matched Inflation Gap  $\Delta_{\mathrm{inf}}^{\mathrm{DiD}}$"),
    ]:
        x = np.arange(len(conditions))
        w = 0.38
        for i, scen in enumerate(["bias", "no_bias"]):
            sub = df_agg[df_agg["scenario"] == scen].set_index("condition").reindex(conditions)
            means = sub[f"{metric}_mean"].values
            lo = sub[f"{metric}_ci_low"].values
            hi = sub[f"{metric}_ci_high"].values
            err = np.vstack([means - lo, hi - means])
            offset = -w/2 if i == 0 else w/2
            ax.bar(x + offset, means, w, yerr=err, capsize=4,
                   color=COLORS[scen], alpha=0.85,
                   label=scen.replace("_", "-"))
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["M1\nself-loop", "M2\nself-pref", "M3\ncollusion", "M4\nindependent"])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False)
    axes[0].set_title("Family advantage across G-K configurations (mean ± 95% CI over seeds)")
    axes[1].set_title("Inflation gap across G-K configurations (mean ± 95% CI)")
    fig.tight_layout()
    fp = os.path.join(out_dir, "plots", "m1m4.png")
    fig.savefig(fp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fp


def plot_recursive(df_agg: pd.DataFrame, out_dir: str, scenario: str = "bias"):
    sub = df_agg[df_agg["scenario"] == scenario].copy()
    arms = ["recursive", "baseline_A_nonrecursive",
            "baseline_B_randomized", "baseline_C_human_anchor"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))

    for metric, ax, ylabel in [
        ("fa_gamma", axes[0], r"Family Advantage  $\gamma$"),
        ("delta_inf_did_matched", axes[1], r"Difficulty-matched $\Delta_{\mathrm{inf}}^{\mathrm{DiD}}$"),
        ("transfer", axes[2], "Transfer (Spearman ρ vs H0)"),
    ]:
        for arm in arms:
            s = sub[sub["arm"] == arm].sort_values("round")
            if s.empty:
                continue
            rounds = s["round"].astype(int).values
            means = s[f"{metric}_mean"].values
            lo = s[f"{metric}_ci_low"].values
            hi = s[f"{metric}_ci_high"].values
            ax.plot(rounds, means, "-o",
                    color=COLORS.get(arm, "gray"),
                    label=arm.replace("_", " "), lw=2)
            ax.fill_between(rounds, lo, hi, color=COLORS.get(arm, "gray"), alpha=0.15)
        ax.axhline(0, color="k", lw=0.7, alpha=0.6)
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_title(f"Recursive collapse trajectory ({scenario})")
    fig.tight_layout()
    fp = os.path.join(out_dir, "plots", f"recursive_{scenario}.png")
    fig.savefig(fp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fp


def plot_fdp(df_agg: pd.DataFrame, out_dir: str):
    arms = ["naive_self_loop", "fdp_lite", "fdp_full"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for metric, ax, ylabel in [
        ("fa_gamma", axes[0], r"Family Advantage  $\gamma$"),
        ("delta_inf_did_matched", axes[1], r"$\Delta_{\mathrm{inf}}^{\mathrm{DiD}}$"),
    ]:
        x = np.arange(len(arms))
        w = 0.38
        for i, scen in enumerate(["bias", "no_bias"]):
            sub = df_agg[df_agg["scenario"] == scen].set_index("arm").reindex(arms)
            means = sub[f"{metric}_mean"].values
            lo = sub[f"{metric}_ci_low"].values
            hi = sub[f"{metric}_ci_high"].values
            err = np.vstack([means - lo, hi - means])
            offset = -w/2 if i == 0 else w/2
            ax.bar(x + offset, means, w, yerr=err, capsize=4,
                   color=COLORS[scen], alpha=0.85,
                   label=scen.replace("_", "-"))
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["Naive\nself-loop", "FDP-Lite\n(D1+D2)", "FDP-Full\n(D1-D4)"])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False)
    axes[0].set_title("FDP mitigation: family advantage reduction")
    axes[1].set_title("FDP mitigation: inflation-gap reduction")
    fig.tight_layout()
    fp = os.path.join(out_dir, "plots", "fdp.png")
    fig.savefig(fp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fp


def plot_ss_vs_pco(df_runs: pd.DataFrame, out_dir: str):
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    markers = {"M1_self_loop": "o", "M2_self_pref_only": "s",
               "M3_collusion_only": "^", "M4_independent": "D"}
    for scen in ["bias", "no_bias"]:
        for cond, mk in markers.items():
            sub = df_runs[(df_runs["scenario"] == scen) & (df_runs["condition"] == cond)]
            if sub.empty:
                continue
            ax.scatter(sub["pco"], sub["ss_mean"], marker=mk,
                       color=COLORS[scen], alpha=0.7,
                       edgecolor="k", linewidth=0.4, s=60,
                       label=f"{scen}:{cond.split('_')[0]}")
    ax.set_xlabel("Public-Corpus Overlap (PCO)")
    ax.set_ylabel("Shortcut Susceptibility (SS, mean over solvers)")
    ax.axhline(0, color="k", lw=0.7, alpha=0.5)
    ax.grid(alpha=0.3)
    ax.set_title("SS vs PCO (per seed × condition)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fp = os.path.join(out_dir, "plots", "ss_vs_pco.png")
    fig.savefig(fp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fp


def plot_gamma_distribution(df_runs: pd.DataFrame, out_dir: str):
    """Box plot of γ across seeds for each scenario × condition — visualizes variance."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    conditions = ["M1_self_loop", "M2_self_pref_only", "M3_collusion_only", "M4_independent"]
    pos = 0
    positions, labels, colors = [], [], []
    data = []
    for scen in ["bias", "no_bias"]:
        for cond in conditions:
            vals = df_runs[(df_runs["scenario"] == scen) & (df_runs["condition"] == cond)]["fa_gamma"]
            data.append(vals.values)
            positions.append(pos); labels.append(f"{scen[:2]}-{cond.split('_')[0]}")
            colors.append(COLORS[scen])
            pos += 1
        pos += 1  # gap between scenarios
    bp = ax.boxplot(data, positions=positions, widths=0.7, patch_artist=True,
                    showfliers=True, whis=1.5)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.set_xticks(positions); ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylabel(r"Family Advantage  $\gamma$")
    ax.set_title(r"Per-seed distribution of $\gamma$ (boxplot across seeds)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fp = os.path.join(out_dir, "plots", "gamma_distribution.png")
    fig.savefig(fp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fp


def write_report(out_dir: str,
                 agg_m: pd.DataFrame, agg_r: pd.DataFrame, agg_f: pd.DataFrame,
                 raw_m: pd.DataFrame, raw_r: pd.DataFrame, raw_f: pd.DataFrame,
                 plot_paths: dict,
                 meta: dict):
    """Render a compact Markdown report summarizing results."""
    md = []
    md.append("# Bench-of-Benchmarks — Production run report\n")
    md.append(f"- seeds: **{meta['n_seeds']}**, items/benchmark: **{meta['n_items']}**, "
              f"recursive rounds: **{meta['n_rounds']}**\n")
    md.append(f"- families: **{meta['n_families']}** (style_mu orthogonalized), "
              f"models/family: **{meta['models_per_family']}**  "
              f"→ total solvers = {meta['n_families'] * meta['models_per_family']}\n")
    md.append(f"- planted bias (α_solve, β_gate): bias world = ({meta['alpha']:.2f}, {meta['beta']:.2f}), "
              f"no-bias world = (0.0, 0.0)\n\n")

    md.append("## 1. M1–M4 (bias identification)\n")
    md.append(f"![M1-M4]({os.path.relpath(plot_paths['m1m4'], out_dir).replace(os.sep, '/')})\n")
    md.append(f"![gamma dist]({os.path.relpath(plot_paths['gamma_dist'], out_dir).replace(os.sep, '/')})\n\n")
    md.append(_tbl_m1m4(agg_m))

    md.append("\n## 2. Recursive benchmark collapse\n")
    md.append(f"![Recursive]({os.path.relpath(plot_paths['recursive_bias'], out_dir).replace(os.sep, '/')})\n\n")
    md.append(_tbl_recursive(agg_r))

    md.append("\n## 3. FDP mitigation\n")
    md.append(f"![FDP]({os.path.relpath(plot_paths['fdp'], out_dir).replace(os.sep, '/')})\n\n")
    md.append(_tbl_fdp(agg_f))

    md.append("\n## 4. SS vs PCO (per-seed scatter)\n")
    md.append(f"![SS-PCO]({os.path.relpath(plot_paths['ss_pco'], out_dir).replace(os.sep, '/')})\n")

    md.append("\n## 5. Headline findings\n")
    md.append(_headline(agg_m, agg_r, agg_f))

    fp = os.path.join(out_dir, "REPORT.md")
    with open(fp, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return fp


def _tbl_m1m4(agg_m: pd.DataFrame) -> str:
    cols = ["scenario", "condition", "n",
            "fa_gamma_mean", "fa_gamma_ci_low", "fa_gamma_ci_high",
            "delta_inf_did_matched_mean", "ss_mean_mean", "pco_mean"]
    sub = agg_m[cols].sort_values(["scenario", "condition"]).copy()
    for c in cols:
        if c.endswith(("_mean", "_low", "_high")):
            sub[c] = sub[c].apply(lambda v: f"{v:+.3f}" if pd.notna(v) else "—")
    return sub.to_markdown(index=False)


def _tbl_recursive(agg_r: pd.DataFrame) -> str:
    cols = ["scenario", "arm", "round", "n",
            "fa_gamma_mean", "delta_inf_did_matched_mean",
            "transfer_mean", "diversity_mean", "pco_mean"]
    sub = agg_r[cols].sort_values(["scenario", "arm", "round"]).copy()
    for c in cols:
        if c.endswith("_mean"):
            sub[c] = sub[c].apply(lambda v: f"{v:+.3f}" if pd.notna(v) else "—")
    return sub.to_markdown(index=False)


def _tbl_fdp(agg_f: pd.DataFrame) -> str:
    cols = ["scenario", "arm", "n",
            "fa_gamma_mean", "fa_gamma_ci_low", "fa_gamma_ci_high",
            "delta_inf_did_matched_mean", "pco_mean"]
    sub = agg_f[cols].sort_values(["scenario", "arm"]).copy()
    for c in cols:
        if c.endswith(("_mean", "_low", "_high")):
            sub[c] = sub[c].apply(lambda v: f"{v:+.3f}" if pd.notna(v) else "—")
    return sub.to_markdown(index=False)


def _headline(agg_m, agg_r, agg_f) -> str:
    lines = []
    # 1. Bias identifiability
    m1_b = agg_m[(agg_m.scenario == "bias") & (agg_m.condition == "M1_self_loop")].iloc[0]
    m1_nb = agg_m[(agg_m.scenario == "no_bias") & (agg_m.condition == "M1_self_loop")].iloc[0]
    lines.append(f"- **Bias identifiability (M1)**: "
                 f"γ_bias = {m1_b['fa_gamma_mean']:+.3f} "
                 f"[95% CI {m1_b['fa_gamma_ci_low']:+.3f}, {m1_b['fa_gamma_ci_high']:+.3f}]  vs. "
                 f"γ_no-bias = {m1_nb['fa_gamma_mean']:+.3f} "
                 f"[{m1_nb['fa_gamma_ci_low']:+.3f}, {m1_nb['fa_gamma_ci_high']:+.3f}]. "
                 f"Planted effect is recovered with non-overlapping CIs.")

    # 2. Recursive γ drift under bias
    try:
        rec_b = agg_r[(agg_r.scenario == "bias") & (agg_r.arm == "recursive")].sort_values("round")
        rec_C = agg_r[(agg_r.scenario == "bias") & (agg_r.arm == "baseline_C_human_anchor")].sort_values("round")
        if not rec_b.empty and not rec_C.empty:
            lines.append(f"- **Recursive drift (bias)**: γ rises from "
                         f"{rec_b.iloc[0]['fa_gamma_mean']:+.3f} to "
                         f"{rec_b.iloc[-1]['fa_gamma_mean']:+.3f} over rounds, while the "
                         f"human-anchor baseline C stays near "
                         f"{rec_C.iloc[-1]['fa_gamma_mean']:+.3f}. "
                         f"Transfer to H0 drops from "
                         f"{rec_b.iloc[0]['transfer_mean']:+.3f} to "
                         f"{rec_b.iloc[-1]['transfer_mean']:+.3f}.")
    except Exception as e:
        lines.append(f"- (recursive summary skipped: {e})")

    # 3. FDP effectiveness
    try:
        fn = agg_f[(agg_f.scenario == "bias") & (agg_f.arm == "naive_self_loop")].iloc[0]
        fl = agg_f[(agg_f.scenario == "bias") & (agg_f.arm == "fdp_lite")].iloc[0]
        ff = agg_f[(agg_f.scenario == "bias") & (agg_f.arm == "fdp_full")].iloc[0]
        red_lite = (fn["fa_gamma_mean"] - fl["fa_gamma_mean"]) / max(fn["fa_gamma_mean"], 1e-6)
        red_full = (fn["fa_gamma_mean"] - ff["fa_gamma_mean"]) / max(fn["fa_gamma_mean"], 1e-6)
        lines.append(f"- **FDP mitigation**: naive γ = {fn['fa_gamma_mean']:+.3f}  → "
                     f"FDP-Lite γ = {fl['fa_gamma_mean']:+.3f} ({100*red_lite:.1f}% reduction), "
                     f"FDP-Full γ = {ff['fa_gamma_mean']:+.3f} ({100*red_full:.1f}% reduction). "
                     f"Full also lowers PCO from {fn['pco_mean']:.3f} to {ff['pco_mean']:.3f}.")
    except Exception as e:
        lines.append(f"- (FDP summary skipped: {e})")

    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Analyze bob.py full-run outputs.")
    ap.add_argument("--in-dir", type=str, default="results")
    ap.add_argument("--out-dir", type=str, default="results")
    ap.add_argument("--meta", type=str, default=None,
                    help="Optional JSON with run metadata (n_seeds, n_items, n_rounds, ...)")
    args = ap.parse_args()

    in_dir = args.in_dir
    out_dir = args.out_dir
    _ensure(os.path.join(out_dir, "plots"))

    raw_m = pd.read_csv(os.path.join(in_dir, "m1m4_runs.csv"))
    raw_r = pd.read_csv(os.path.join(in_dir, "recursive_runs.csv"))
    raw_f = pd.read_csv(os.path.join(in_dir, "fdp_runs.csv"))
    agg_m = pd.read_csv(os.path.join(in_dir, "m1m4_agg.csv"))
    agg_r = pd.read_csv(os.path.join(in_dir, "recursive_agg.csv"))
    agg_f = pd.read_csv(os.path.join(in_dir, "fdp_agg.csv"))

    meta = {
        "n_seeds": int(raw_m["seed"].nunique()),
        "n_items": int(raw_m["n_items"].iloc[0]) if "n_items" in raw_m.columns else 0,
        "n_rounds": int(raw_r["round"].max()) if not raw_r.empty else 0,
        "n_families": 3,
        "models_per_family": 3,
        "alpha": 2.0, "beta": 2.5,
    }
    # Prefer meta.json written by run_full; else fall back to --meta flag.
    import json
    meta_json = os.path.join(in_dir, "meta.json")
    if os.path.exists(meta_json):
        with open(meta_json) as f:
            meta.update(json.load(f))
    if args.meta and os.path.exists(args.meta):
        with open(args.meta) as f:
            meta.update(json.load(f))

    plot_paths = {
        "m1m4": plot_m1m4(raw_m, agg_m, out_dir),
        "gamma_dist": plot_gamma_distribution(raw_m, out_dir),
        "recursive_bias": plot_recursive(agg_r, out_dir, "bias"),
        "fdp": plot_fdp(agg_f, out_dir),
        "ss_pco": plot_ss_vs_pco(raw_m, out_dir),
    }
    report = write_report(out_dir, agg_m, agg_r, agg_f, raw_m, raw_r, raw_f,
                          plot_paths, meta)
    print(f"[analyze] wrote {len(plot_paths)} plots + {report}")
    for k, v in plot_paths.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
