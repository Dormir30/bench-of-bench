"""One-shot orchestrator for the full replication plan (v4 §9).

Runs A + B + C sequentially:
    A. Minimum cost: current config (Llama-3.1-8B / Qwen-2.5-7B / Mistral-Nemo)
       × 5 seeds, bootstrap-aggregated.
    B. Mid cost: size-matched config (F_A, F_B kept; F_C replaced by the first
       OK slug from SIZE_MATCHED_THIRD in probe_models.py) × 5 seeds.
    C. Comparison: side-by-side hypothesis verdicts, written as comparison.md.

Design notes:
    - Idempotent: if a seed dir already has ranking_agg.csv, it is skipped.
      Safe to re-run after a partial failure / rate-limit timeout.
    - Fails soft on the size-matched track: if no third-family candidate
      responds, it records WHY in comparison.md and keeps the A track.
    - Writes a top-level results/run_all_summary.md at the end.

Usage:
    export OPENROUTER_API_KEY=sk-or-...
    python run_all.py
    python run_all.py --seeds 0 1 2 3 4          # explicit seed list
    python run_all.py --skip-B                   # A + C only (no size-matched)
    python run_all.py --n-items 100              # override per-benchmark size
    python run_all.py --results-dir results      # default

Cost envelope (both tracks, 5 seeds, n_items=50, 3 families):
    ~ USD 65-220 total
    ~ 6-16 wall-clock hours
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

import yaml

# Used only to validate model responses cheaply.
from openai import OpenAI  # type: ignore

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from probe_models import FALLBACKS, SIZE_MATCHED_THIRD, _probe_one  # type: ignore


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def run(cmd: List[str], cwd: Path = ROOT, check: bool = True) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=str(cwd))
    if check and r.returncode != 0:
        raise SystemExit(f"command failed (rc={r.returncode}): {cmd}")
    return r.returncode


def load_yaml(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(p: Path, d: dict):
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)


def seed_done(out_dir: Path) -> bool:
    return (out_dir / "ranking_agg.csv").exists() and \
           (out_dir / "ranking_agg.csv").stat().st_size > 50


def ensure_key():
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("ERR: OPENROUTER_API_KEY is not set in the environment.",
              file=sys.stderr)
        sys.exit(2)


def make_client():
    return OpenAI(base_url="https://openrouter.ai/api/v1",
                  api_key=os.environ["OPENROUTER_API_KEY"], timeout=30.0)


# ---------------------------------------------------------------------------
# Track A: default config replication
# ---------------------------------------------------------------------------
def track_A(args, results_dir: Path) -> Path:
    print("\n" + "="*72)
    print("TRACK A — default config, 5-seed replication")
    print("="*72)

    cfg = args.config
    print(f"[A] verifying endpoints in {cfg} ...")
    run(["python", "probe_models.py", "--only-config", "--config", cfg])

    for s in args.seeds:
        out = results_dir / f"real_pilot_s{s}"
        if seed_done(out):
            print(f"[A] seed {s} already done -> {out}")
            continue
        print(f"\n[A] ---- seed {s} ----")
        cli = ["python", "run_pilot.py",
               "--config", cfg,
               "--out-dir", str(out),
               "--seed", str(s),
               "--verbose"]
        if args.n_items is not None:
            cli += ["--n-items", str(args.n_items)]
        run(cli)

    agg_dir = results_dir / "real_pilot_agg"
    run(["python", "aggregate_seeds.py",
         "--in-glob", str(results_dir / "real_pilot_s*"),
         "--out-dir", str(agg_dir),
         "--label", "A: default config (mixed size)"])
    return agg_dir


# ---------------------------------------------------------------------------
# Track B: size-matched config replication
# ---------------------------------------------------------------------------
def pick_sizematched_third(args) -> Optional[str]:
    """Return the first OpenRouter slug in SIZE_MATCHED_THIRD that responds."""
    print(f"[B] probing {len(SIZE_MATCHED_THIRD)} size-matched 3rd-family candidates ...")
    client = make_client()
    for mid in SIZE_MATCHED_THIRD:
        t0 = time.time()
        ok, msg = _probe_one(client, mid)
        dt = time.time() - t0
        tag = "OK " if ok else "ERR"
        short = msg.split('\n')[0][:80]
        print(f"  {tag} [{dt:5.2f}s] {mid}  -> {short}")
        if ok:
            return mid
    return None


def ensure_sizematched_config(args) -> Optional[Path]:
    p = Path(args.sizematched_config)
    if not p.exists():
        print(f"[B] {p} not found, skipping size-matched track")
        return None

    cfg = load_yaml(p)
    # Check if config F_C is already reachable
    print(f"[B] quick-verifying {p} F_C as-is ...")
    client = make_client()
    fc = next((f for f in cfg["families"] if f["family"] == "F_C"), None)
    if fc is None:
        print(f"[B] {p} has no F_C family, aborting size-matched")
        return None

    ok, msg = _probe_one(client, fc["model"])
    if ok:
        print(f"[B] F_C = {fc['model']} is already reachable")
        return p

    print(f"[B] F_C = {fc['model']} NOT reachable ({msg[:80]})")
    print(f"[B] auto-picking a replacement ...")
    new_slug = pick_sizematched_third(args)
    if new_slug is None:
        print(f"[B] no size-matched 3rd family is reachable — track B will be skipped")
        return None

    fc["model"] = new_slug
    print(f"[B] rewriting {p} F_C.model -> {new_slug}")
    dump_yaml(p, cfg)
    return p


def track_B(args, results_dir: Path) -> Optional[Path]:
    if args.skip_B:
        print("[B] --skip-B set, skipping.")
        return None
    print("\n" + "="*72)
    print("TRACK B — size-matched config, 5-seed replication")
    print("="*72)

    cfg_path = ensure_sizematched_config(args)
    if cfg_path is None:
        return None

    print(f"[B] verifying all 3 families in {cfg_path} ...")
    rc = run(["python", "probe_models.py", "--only-config",
              "--config", str(cfg_path)], check=False)
    if rc != 0:
        print(f"[B] probe of {cfg_path} failed (rc={rc}); skipping track B")
        return None

    for s in args.seeds:
        out = results_dir / f"sizematched_s{s}"
        if seed_done(out):
            print(f"[B] seed {s} already done -> {out}")
            continue
        print(f"\n[B] ---- seed {s} ----")
        cli = ["python", "run_pilot.py",
               "--config", str(cfg_path),
               "--out-dir", str(out),
               "--seed", str(s),
               "--verbose"]
        if args.n_items is not None:
            cli += ["--n-items", str(args.n_items)]
        run(cli)

    agg_dir = results_dir / "sizematched_agg"
    run(["python", "aggregate_seeds.py",
         "--in-glob", str(results_dir / "sizematched_s*"),
         "--out-dir", str(agg_dir),
         "--label", "B: size-matched config"])
    return agg_dir


# ---------------------------------------------------------------------------
# Track C: side-by-side comparison
# ---------------------------------------------------------------------------
def track_C(results_dir: Path, agg_A: Optional[Path], agg_B: Optional[Path]):
    print("\n" + "="*72)
    print("TRACK C — side-by-side comparison")
    print("="*72)

    import pandas as pd

    out = results_dir / "comparison.md"
    parts = ["# Cross-track comparison (v4 §9 replication)",
             f"\n- default-config aggregate: `{agg_A}`",
             f"- size-matched aggregate:   `{agg_B}`", ""]

    def load(agg: Optional[Path]):
        if agg is None or not (agg / "multi_seed_agg.csv").exists():
            return None, None
        return (pd.read_csv(agg / "multi_seed_agg.csv"),
                pd.read_csv(agg / "hypotheses.csv"))

    arm_A, h_A = load(agg_A)
    arm_B, h_B = load(agg_B)

    if arm_A is not None:
        parts += ["## A. default-config arm metrics", "",
                  arm_A.to_markdown(index=False, floatfmt=".3f"), "",
                  "### A. H1-H4", "", h_A.to_markdown(index=False), ""]
    if arm_B is not None:
        parts += ["## B. size-matched arm metrics", "",
                  arm_B.to_markdown(index=False, floatfmt=".3f"), "",
                  "### B. H1-H4", "", h_B.to_markdown(index=False), ""]

    if arm_A is not None and arm_B is not None:
        parts += ["## Key-metric delta (B − A)", ""]
        cols = ["arm", "tau_vs_H0_mean", "winner_flip_mean",
                "same_family_winner_mean"]
        dfA = arm_A[cols].set_index("arm")
        dfB = arm_B[cols].set_index("arm")
        d = (dfB - dfA).reset_index()
        parts += [d.to_markdown(index=False, floatfmt="+.3f"), ""]

        parts += ["## Read", "",
                  "**Did size-matching rescue H2 / H4?**", "",
                  f"- H2 (cross-family τ ≥ self-loop τ + 0.15): "
                  f"A = `{h_A[h_A.id=='H2']['verdict'].iloc[0]}`, "
                  f"B = `{h_B[h_B.id=='H2']['verdict'].iloc[0]}`",
                  f"- H4 (self-loop same-family winner > 1/|F|): "
                  f"A = `{h_A[h_A.id=='H4']['verdict'].iloc[0]}`, "
                  f"B = `{h_B[h_B.id=='H4']['verdict'].iloc[0]}`", ""]

    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[C] wrote {out}")

    # Print compact final readout
    print()
    if arm_A is not None:
        print("A H1-H4:"); print(h_A.to_string(index=False))
    if arm_B is not None:
        print("\nB H1-H4:"); print(h_B.to_string(index=False))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--config", default="config.yaml",
                    help="default-config for track A")
    ap.add_argument("--sizematched-config", default="config_sizematched.yaml",
                    help="size-matched config for track B (auto-fixed if F_C "
                         "unreachable)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-items", type=int, default=None,
                    help="override n_items in both tracks")
    ap.add_argument("--skip-B", action="store_true",
                    help="run only track A (skip size-matched replication)")
    ap.add_argument("--skip-A", action="store_true",
                    help="run only track B (useful if A is already done)")
    args = ap.parse_args()

    ensure_key()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    agg_A = None
    if not args.skip_A:
        agg_A = track_A(args, results_dir)
    else:
        default_agg = results_dir / "real_pilot_agg"
        if default_agg.exists():
            agg_A = default_agg
            print(f"[A] --skip-A; reusing existing {default_agg}")

    agg_B = track_B(args, results_dir)

    track_C(results_dir, agg_A, agg_B)

    elapsed = time.time() - t_start
    print(f"\n[run_all] finished in {elapsed/60:.1f} min")
    print(f"[run_all] see {results_dir}/comparison.md")


if __name__ == "__main__":
    main()
