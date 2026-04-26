"""1-day real-LLM pilot orchestrator.

Pipeline
    1. Load config.yaml (3 families × 1 model each; anchor N_H0; n_items).
    2. Build backends for all families.
    3. Load human anchor (GSM8K subset).
    4. Build all arm benchmarks (self / cross / anchor-mixed).
    5. Run every solver on every benchmark.
    6. Compute ranking metrics vs H0 and dump CSVs.

Scale (1 day budget):
    3 families × 1 model × n_items=50 math problems × 3 arms + 50 anchor
        = 3*50*3 + 50 ≈ 200 synth problems + 50 anchor = 250
    Each solved by 3 solvers + 1 self-consistency check per gen.
    Total API calls  : ~600 gen + ~600 gate + ~750 solve ≈ 2000.
    Walltime on API  : 30-90 min.
    Walltime on GPU  : 4-12 GPU-hours @ 13B class models.

Usage:
    python run_pilot.py                 # default config.yaml
    python run_pilot.py --config my.yaml --out-dir results/real_pilot
    python run_pilot.py --dry-run       # echo backend smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import pandas as pd

# allow "python run_pilot.py" from the repo root
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from real_pilot.backends import build_backend, EchoBackend, MockBackend, LLMBackend
from real_pilot.anchor import load_human_anchor
from real_pilot.conditions import build_all_conditions
from real_pilot.metrics import summarize, aggregate_by_arm
from real_pilot.solve import evaluate_all_solvers


def _load_config(path: Path) -> dict:
    import yaml
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_backends(specs: List[dict], dry_run: bool) -> List[LLMBackend]:
    if dry_run:
        return [MockBackend(family=s["family"], model_id=s["model"]) for s in specs]
    return [build_backend(s) for s in specs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="results/real_pilot")
    ap.add_argument("--dry-run", action="store_true",
                    help="use MockBackend for all families (no API / no GPU)")
    ap.add_argument("--verbose", action="store_true")
    # --- CLI overrides (take precedence over config.yaml) ---
    ap.add_argument("--seed", type=int, default=None,
                    help="override config.yaml's seed (for multi-seed replicates)")
    ap.add_argument("--n-items", type=int, default=None,
                    help="override config.yaml's n_items")
    ap.add_argument("--n-anchor", type=int, default=None,
                    help="override config.yaml's n_anchor")
    ap.add_argument("--anchor-fraction", type=float, default=None,
                    help="override config.yaml's anchor_fraction (λ in Cor 3.2)")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise SystemExit(f"config not found: {cfg_path}")
    cfg = _load_config(cfg_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_items        = int(args.n_items if args.n_items is not None else cfg.get("n_items", 50))
    n_anchor       = int(args.n_anchor if args.n_anchor is not None else cfg.get("n_anchor", 50))
    anchor_frac    = float(args.anchor_fraction if args.anchor_fraction is not None
                           else cfg.get("anchor_fraction", 0.30))
    anchor_name    = cfg.get("anchor", "gsm8k")
    seed           = int(args.seed if args.seed is not None else cfg.get("seed", 0))
    families_cfg   = cfg["families"]       # list of dicts with {family, backend, model, ...}
    family_names   = [f["family"] for f in families_cfg]

    print(f"[pilot] families = {family_names}")
    print(f"[pilot] n_items per benchmark = {n_items}; anchor λ = {anchor_frac}")
    print(f"[pilot] seed = {seed}; dry_run = {args.dry_run}")

    # ---- 1. Build backends (gen=gate=solve all share the same family set)
    backends = _build_backends(families_cfg, dry_run=args.dry_run)

    # ---- 2. Human anchor
    anchor = load_human_anchor(name=anchor_name, n=n_anchor, seed=seed)
    print(f"[pilot] anchor: {anchor.name} with {len(anchor)} problems "
          f"(source={anchor.metadata.get('source')})")

    # ---- 3. Arm benchmarks (this is the expensive step)
    bmarks = build_all_conditions(
        families=family_names,
        backends=backends,
        n_items=n_items,
        anchor=anchor,
        anchor_fraction=anchor_frac,
        seed=seed,
        verbose=args.verbose,
    )
    for name, b in bmarks.items():
        path = out_dir / "benchmarks" / f"{name}.jsonl"
        b.to_jsonl(path)
    print(f"[pilot] built {len(bmarks)} benchmarks → {out_dir/'benchmarks'}/")

    # ---- 4. Solve loop
    frames = []
    for name, bench in bmarks.items():
        if args.verbose:
            print(f"[pilot] solving {name} ({len(bench)} problems) with "
                  f"{len(backends)} solvers")
        df = evaluate_all_solvers(backends, bench, verbose=args.verbose)
        df["benchmark"] = name   # already set inside, but be explicit
        frames.append(df)
    long_df = pd.concat(frames, ignore_index=True)
    long_df.to_csv(out_dir / "pilot_long.csv", index=False)
    print(f"[pilot] wrote {len(long_df)} rows → {out_dir/'pilot_long.csv'}")

    # ---- 5. Metrics
    summary = summarize(long_df, anchor_name=anchor.name)
    summary.to_csv(out_dir / "ranking_summary.csv", index=False)
    agg = aggregate_by_arm(summary)
    agg.to_csv(out_dir / "ranking_agg.csv", index=False)

    with (out_dir / "run_config.json").open("w") as f:
        # Record the *effective* values after CLI overrides, not the raw config.
        eff_cfg = {**cfg,
                   "n_items": n_items,
                   "n_anchor": n_anchor,
                   "anchor_fraction": anchor_frac,
                   "seed": seed}
        json.dump({**eff_cfg, "out_dir": str(out_dir),
                   "anchor_source": anchor.metadata.get("source"),
                   "dry_run": args.dry_run,
                   "n_long_rows": len(long_df)}, f, indent=2)

    print("\n[pilot] === summary by arm ===")
    print(agg.to_string(index=False))
    print(f"\n[pilot] done. see {out_dir}/")


if __name__ == "__main__":
    main()
