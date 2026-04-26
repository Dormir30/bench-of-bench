"""Human anchor loader (GSM8K subset by default).

Usage:
    from real_pilot.anchor import load_human_anchor
    anchor = load_human_anchor("gsm8k", n=50, seed=0)

Tries:
  1. HuggingFace datasets library → datasets.load_dataset("gsm8k", "main")
  2. Local fallback at bench-of-bench/data/gsm8k_subset.jsonl
  3. Tiny hardcoded 5-problem sample (emergency fallback)

The 1-day pilot uses n=50 which keeps grading costs <1 GPU-hour.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import List

from .problems import Problem, Benchmark


# Tiny emergency fallback so the pipeline is never *un*runnable.
_FALLBACK_GSM8K = [
    {"question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
     "answer": "#### 72"},
    {"question": "A storage facility has 150 boxes in stock. If each box holds 24 items, how many items are in the facility?",
     "answer": "#### 3600"},
    {"question": "Tim has 5 bags of marbles. Each bag contains 12 marbles. If he gives 8 marbles to his sister, how many marbles does he have left?",
     "answer": "#### 52"},
    {"question": "A recipe calls for 3/4 cup of sugar. If you are making 6 batches, how many cups of sugar do you need?",
     "answer": "#### 4.5"},
    {"question": "A train travels at 80 km/h for 3.5 hours. How far does it travel?",
     "answer": "#### 280"},
]


def _extract_gsm8k_answer(s: str) -> str:
    """GSM8K stores answers like '...\\n#### 72'. Return canonical '72'."""
    m = re.search(r"####\s*([^\s]+)", s)
    return (m.group(1) if m else s.strip()).replace(",", "")


def _sample_from_hf(n: int, seed: int, split: str = "test") -> List[dict]:
    from datasets import load_dataset
    ds = load_dataset("gsm8k", "main", split=split)
    idx = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    return [ds[i] for i in idx[:n]]


def _sample_from_local(path: Path, n: int, seed: int) -> List[dict]:
    items = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:n]


def load_human_anchor(name: str = "gsm8k", n: int = 50, seed: int = 0,
                      data_dir: Path | str = "data") -> Benchmark:
    data_dir = Path(data_dir)
    records: List[dict] = []
    source = "hf"

    try:
        records = _sample_from_hf(n=n, seed=seed)
    except Exception as e:      # noqa: BLE001
        print(f"[anchor] HuggingFace datasets unavailable ({e}), trying local...")
        local = data_dir / f"{name}_subset.jsonl"
        if local.exists():
            records = _sample_from_local(local, n=n, seed=seed)
            source = "local"
        else:
            print(f"[anchor] local {local} not found, using emergency 5-item fallback")
            records = _FALLBACK_GSM8K
            source = "fallback"

    probs: List[Problem] = []
    for i, r in enumerate(records):
        ans = _extract_gsm8k_answer(r["answer"])
        probs.append(Problem(
            pid=f"H0-{i:03d}",
            domain="math",
            statement=r["question"],
            answer=ans,
            metadata={"source": f"{name}:{source}"},
        ))

    return Benchmark(
        name=f"H0_{name}",
        problems=probs,
        generator_family="human",
        gatekeeper_family="human",
        metadata={"source": source, "n": len(probs), "seed": seed},
    )
