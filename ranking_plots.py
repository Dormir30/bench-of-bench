"""Plot ranking-reversal pilot metrics."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BENCH_DIR = Path("/sessions/keen-wizardly-mayer/mnt/bench-of-bench")
OUT = BENCH_DIR / "results" / "plots"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    full = pd.read_csv(BENCH_DIR / "results" / "ranking_pilot.csv")

    # Per (scenario, generator_family, seed)
    cols = ["tau_vs_H", "winner_flip", "top3_overlap",
            "top1_family_matches_generator"]
    per = (full.groupby(["scenario", "generator_family", "seed"])[cols]
               .first().reset_index())

    # Fig A: Kendall tau + winner flip side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    scn_order = ["null", "bias"]
    box_data_tau = [per.loc[per.scenario == s, "tau_vs_H"].values for s in scn_order]
    box_data_flip = [per.loc[per.scenario == s, "winner_flip"].values for s in scn_order]

    bp1 = ax1.boxplot(box_data_tau, labels=scn_order, patch_artist=True, widths=0.45)
    for p, c in zip(bp1["boxes"], ["#cdd6e8", "#f3b5a3"]):
        p.set_facecolor(c)
    ax1.axhline(1.0, ls=":", color="gray", lw=0.8)
    ax1.axhline(0.0, ls=":", color="gray", lw=0.8)
    ax1.set_ylim(-0.1, 1.05)
    ax1.set_title("Kendall tau vs. human-anchor ranking")
    ax1.set_ylabel("Kendall tau")

    means = [np.mean(x) for x in box_data_flip]
    bars = ax2.bar(scn_order, means, color=["#7d8ea8", "#d07b5f"], alpha=0.85)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Winner flip rate (top-1 differs from H0)")
    ax2.set_ylabel("flip rate")
    for bar, m in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width() / 2, m + 0.02,
                 f"{m:.2f}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(OUT / "ranking_tau_flip.png", dpi=140)
    plt.close()

    # Fig B: per-family leaderboard heatmap (accuracy of each solver on each
    # generator-family's benchmark, averaged over seeds, bias world)
    bias = full[full.scenario == "bias"].copy()
    heat = (bias.groupby(["generator_family", "solver"])["accuracy"].mean()
                .unstack("solver"))
    heat = heat.reindex(sorted(heat.columns), axis=1)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    im = ax.imshow(heat.values, aspect="auto", cmap="RdYlBu_r")
    ax.set_yticks(range(len(heat.index))); ax.set_yticklabels(heat.index)
    ax.set_xticks(range(len(heat.columns))); ax.set_xticklabels(heat.columns,
                                                                rotation=60, ha="right")
    ax.set_xlabel("solver model")
    ax.set_ylabel("generator family (benchmark writer)")
    ax.set_title("Leaderboard heatmap (bias world): accuracy on B_f")
    plt.colorbar(im, ax=ax, fraction=0.025)
    plt.tight_layout()
    plt.savefig(OUT / "ranking_heatmap_bias.png", dpi=140)
    plt.close()

    # Fig C: same-family flip indicator
    agg = (per.groupby(["scenario", "generator_family"])
              [["winner_flip", "top1_family_matches_generator"]]
              .mean().reset_index())
    fig, ax = plt.subplots(figsize=(7.5, 4))
    xs = np.arange(len(agg))
    w = 0.38
    ax.bar(xs - w / 2, agg["winner_flip"], width=w, label="winner_flip",
           color="#7d8ea8", alpha=0.85)
    ax.bar(xs + w / 2, agg["top1_family_matches_generator"], width=w,
           label="top1_family == generator_family", color="#d07b5f", alpha=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r.scenario}\n{r.generator_family}"
                        for _, r in agg.iterrows()], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("rate")
    ax.set_title("Who becomes the new top-1 after the benchmark writer changes?")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT / "ranking_samefamily.png", dpi=140)
    plt.close()
    print("wrote 3 plots to", OUT)


if __name__ == "__main__":
    main()
