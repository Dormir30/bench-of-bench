# Bench-of-Benchmarks

Anonymous code and data release for the NeurIPS 2026 Evaluations & Datasets Track submission:

> **Bench-of-Benchmarks: When the Benchmark-Writer Rewrites the Leaderboard**

This repository contains the simulation pipeline, the 1-day real-LLM feasibility pilot,
and the LaTeX source of the submission. Author identity is anonymized for double-blind review.

## What's in here

| Path | What it is |
|---|---|
| `bob.py` | Core G-K-S simulation engine (synthetic items, planted bias, M1-M4 ablations, recursive collapse, FDP arms) |
| `analyze.py` | Aggregates simulation runs into `results/m1m4_*.csv`, `results/recursive_*.csv`, `results/fdp_*.csv` and produces the simulation plots |
| `run_all.py` | One-shot driver: runs the 5-seed simulation grid + analysis + plots |
| `run_pilot.py` | Driver for the 1-day real-LLM pilot via OpenRouter (3 families x 10 benchmarks x 50 items) |
| `analyze_pilot.py` | Aggregates pilot outcomes into ranking metrics (Kendall tau, winner-flip, same-family) |
| `ranking_analysis.py`, `ranking_plots.py` | Per-arm ranking summaries and figures |
| `aggregate_seeds.py` | 5-seed aggregator for the pre-registered replication design (Section 9 of the paper) |
| `probe_models.py` | OpenRouter availability probe (verifies which model slugs are still served) |
| `real_pilot/` | Pilot pipeline package: `problems`, `generate`, `anchor`, `solve`, `grade`, `metrics`, `conditions`, `backends` |
| `config.yaml` | Pre-registered hyperparameters (seeds, families, item counts, lambda, alpha/beta) |
| `config_sizematched.yaml` | Replication config for the size-matched, multi-seed, counterbalanced upgrade |
| `run_replicates.sh`, `run_sizematched.sh` | Shell drivers for batch simulation + replication |
| `results/` | CSV outputs and plots from the simulation; pilot data under `results/real_pilot/` |
| `neurips_v1/` | LaTeX submission bundle (main.tex, references.bib, neurips_2026.sty, checklist.tex, figures/, croissant.json) |
| `DATASHEET.md` | Datasheet for Datasets (Gebru et al. 2021) describing the released artifacts |

The submission PDF itself (`neurips_v1/main.pdf`) is intentionally **not** committed; reviewers see it through OpenReview, and this repo is meant to be a code/data companion only.

## Reproducing the paper

### Controlled simulation (Section 5 of the paper)

```bash
pip install -e .                       # numpy, scipy, pandas, matplotlib, pyyaml
python run_all.py --config config.yaml
```

Wall-clock: ~30 minutes on a single CPU machine (5 seeds x 200 items x 12 solvers,
4 ablations, 4 recursive rounds, 3 FDP arms).

Output: `results/m1m4_*.csv`, `results/recursive_*.csv`, `results/fdp_*.csv`,
`results/plots/{m1m4,recursive_bias,fdp,ss_vs_pco,gamma_distribution}.png`,
`results/REPORT.md`.

### Real-LLM 1-day feasibility pilot (Section 6)

```bash
export OPENROUTER_API_KEY=sk-or-...
python probe_models.py                 # sanity-check that family slugs are served
python run_pilot.py --config config.yaml
python analyze_pilot.py
```

Wall-clock: ~1 day, ~$15 in OpenRouter API fees for 1485 solver calls + 14 generator/gatekeeper batches.

Output: `results/real_pilot/pilot_long.csv`, `results/real_pilot/ranking_*.csv`,
`results/real_pilot/benchmarks/*.jsonl`.

### Pre-registered replication (Section 9)

```bash
bash run_sizematched.sh                # 5 seeds x size-matched 7-8B families x lambda sweep
```

Wall-clock estimate (Section 9, Cost envelope):
* OpenRouter: ~$80-150, ~12-24 hours
* Self-hosted on 2x A100: ~36 GPU-hours

## License

* **Code** (`*.py`, `*.sh`, `*.yaml`, `*.tex`): MIT, see `LICENSE`.
* **Data** (`results/**/*.csv`, `results/**/*.jsonl`, `results/plots/**/*.png`,
  `croissant.json`): CC-BY-4.0.

GSM8K~\citep{cobbe2021gsm8k} is used as the human anchor under its original MIT license.

## Anonymous review

This repository is mirrored to `https://anonymous.4open.science/r/bench-of-bench-XXXX/`
for double-blind review. The mirror strips author identity from commit metadata.

## Citation

```bibtex
@inproceedings{anonymous2026benchofbench,
  title={Bench-of-Benchmarks: When the Benchmark-Writer Rewrites the Leaderboard},
  author={Anonymous},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS) Evaluations \& Datasets Track},
  year={2026},
  note={Under review}
}
```
