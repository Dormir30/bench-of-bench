# real_pilot — 1-day real-LLM ranking-reversal pilot

Code backing §6 of `bench_of_bench_paper_v3_1day.pdf`.

## What it does

Runs the minimal experiment to check whether synthetic benchmarks written by
three different LLM families disagree with a human benchmark (GSM8K) on the
solver leaderboard. We build three arms:

1. **Self-loop** — generator = gatekeeper = family *f* (for each *f*)
2. **Cross-family (FDP-Lite)** — generator = *f*, gatekeeper ≠ *f*
3. **Anchor-mixed** — self-loop with λ = 0.30 replaced by GSM8K items

…then measure Kendall τ / winner flip / top-3 overlap / same-family winner
against the GSM8K anchor (H0).

## Files

| file | role |
| --- | --- |
| `backends.py` | `OpenAIBackend`, `HFBackend`, `EchoBackend`, `MockBackend`, `build_backend()` |
| `problems.py` | `Problem` / `Benchmark` dataclasses + JSONL I/O |
| `anchor.py` | `load_human_anchor()` — GSM8K → HF datasets → local JSONL → fallback |
| `grade.py` | `extract_answer()` / `grade_math()` (sympy fallback) |
| `generate.py` | `generate_candidates`, `self_consistency_check`, `gate_accept`, `build_synthetic_benchmark`, `mix_anchor` |
| `solve.py` | `solve_one`, `solve_benchmark`, `evaluate_all_solvers` |
| `conditions.py` | `build_self_loop`, `build_cross_family`, `build_anchor_mixed`, `build_all_conditions`, `arm_of`, `generator_of` |
| `metrics.py` | `leaderboard`, `kendall_tau`, `winner_flip`, `topk_overlap`, `same_family_winner`, `fa_residual`, `summarize`, `aggregate_by_arm` |

Top-level scripts in the repo root:

| file | role |
| --- | --- |
| `run_pilot.py` | main orchestrator (generate → solve → metrics → CSV) |
| `analyze_pilot.py` | plots + markdown report from the CSVs |
| `config.yaml` | 3-family model spec |

## Installation

```bash
pip install pandas pyyaml scipy matplotlib openai
# optional, for the HF backend:
pip install transformers torch accelerate datasets
# optional, for sympy-based math grading:
pip install sympy
```

## Dry run (no network, no GPU)

Uses `MockBackend` for all three families — exercises the full pipeline end
to end in ~1 second. Good for CI and for sanity-checking your config.

```bash
python run_pilot.py --dry-run --verbose
python analyze_pilot.py --in-dir results/real_pilot
```

## Real run via API (recommended for 1-day scope)

1. Pick an OpenAI-compatible provider (OpenRouter, TogetherAI, Groq, etc.)
2. Export the API key, e.g. `export OPENROUTER_API_KEY=sk-or-...`
3. Edit `config.yaml` if you want different models.
4. Launch:

```bash
python run_pilot.py --config config.yaml --out-dir results/real_pilot --verbose
python analyze_pilot.py --in-dir results/real_pilot
```

Expected cost: ~USD 5–20 for the default 3×7B / GSM8K-50 setup, ~30–90
wall-minutes depending on provider latency.

## Real run via local GPU

Edit `config.yaml` to use `backend: hf` instead of `backend: openai` (there's
a commented example at the bottom of the file). Expected: 4–12 GPU-hours on
2× A100 40–80 GB for the full 3-family × 50-item × 10-benchmark sweep.

## Outputs

```
results/real_pilot/
├── benchmarks/                  # one JSONL per benchmark (problems + metadata)
├── pilot_long.csv               # solver × problem outcomes
├── ranking_summary.csv          # per-benchmark ranking metrics vs H0
├── ranking_agg.csv              # per-arm averages
├── run_config.json              # snapshot of inputs
├── report.md                    # markdown summary (H1–H4 readout)
└── plots/
    ├── tau_by_arm.png
    ├── winner_flip.png
    ├── same_family.png
    └── fa_residual.png
```

## Hypotheses the pilot registers (§6.1 of the paper)

- **H1.** self-loop Kendall τ(synth, H0) ≤ 0.5 and winner flip rate ≥ 50%.
- **H2.** cross-family τ ≥ self-loop τ + 0.15.
- **H3.** anchor-mixed (λ = 0.30) winner flip ≤ self-loop winner flip − 15pp.
- **H4.** self-loop same-family winner rate > 1/|F| + 2σ (item bootstrap).

## Troubleshooting

- **"HuggingFace datasets unavailable"** — either `pip install datasets` or
  drop a `data/gsm8k_subset.jsonl` in the repo (one JSON object per line
  with `question` / `answer` keys). The loader falls back to a 5-item
  hardcoded sample if both fail, so the pipeline never hard-crashes.
- **Gatekeeper accepts everything** — the default gatekeeper prompt is
  strict but some providers ignore the system role; swap in a stronger
  gate by editing `_GATE_SYSTEM` in `generate.py`.
- **NaN τ in report** — happens when all solvers have identical accuracy
  on a benchmark (common in the `--dry-run` smoke test). Real LLMs rarely
  tie, so this should not appear in a real run.
