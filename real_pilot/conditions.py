r"""Condition / arm assembly.

We compare three *benchmark construction conditions* (arms), each evaluated
against the same set of solvers. This is the experimental contract that lets
us measure "who writes the benchmark changes the leaderboard".

Arms
----
1. ``self_loop`` — Generator = Gatekeeper = family f (for all f in F).
       Produces |F| benchmarks. Each is expected to favor solvers from f.

2. ``cross_family`` (FDP-Lite) — Generator = f, Gatekeeper != f.
       We pick the gatekeeper uniformly from F \ {f}. This is the cheap
       version of the Family-Disjoint Protocol; it does NOT enforce
       full disjointness between generator and solver, because we intend
       to still evaluate *every* solver on every benchmark. FDP-Lite just
       removes in-family gating — this is the minimum needed to break the
       self-preference channel proved in Prop 2.

3. ``anchor_mixed`` — Take the self_loop benchmark of f and replace a
       fraction lambda of items with human-written anchor (GSM8K). Per Cor 3.2,
       alpha effectively scales by (1 - lambda), so the reversal threshold moves.
       We use lambda = 0.30 in the 1-day pilot (cheap and still visible).

Each arm returns a dict: {benchmark_name -> Benchmark} so downstream
metric code does not care about the arm identity.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

from .backends import LLMBackend
from .generate import build_synthetic_benchmark, mix_anchor
from .problems import Benchmark


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _find(backends: Sequence[LLMBackend], family: str) -> LLMBackend:
    for b in backends:
        if b.family == family:
            return b
    raise KeyError(f"no backend with family={family}")


def _pick_other(families: Sequence[str], f: str, rng: random.Random) -> str:
    others = [g for g in families if g != f]
    if not others:
        raise ValueError("cross_family needs >=2 families")
    return rng.choice(others)


# ---------------------------------------------------------------------------
# Arm assemblers
# ---------------------------------------------------------------------------
def build_self_loop(
    families: Sequence[str],
    backends: Sequence[LLMBackend],
    n_items: int,
    seed_examples: Optional[Sequence[dict]] = None,
    verbose: bool = False,
) -> Dict[str, Benchmark]:
    out: Dict[str, Benchmark] = {}
    for f in families:
        b = _find(backends, f)
        name = f"B_self_{f}"
        out[name] = build_synthetic_benchmark(
            generator=b, gatekeeper=b,
            n_items=n_items, name=name,
            seed_examples=seed_examples, verbose=verbose,
        )
    return out


def build_cross_family(
    families: Sequence[str],
    backends: Sequence[LLMBackend],
    n_items: int,
    seed: int = 0,
    seed_examples: Optional[Sequence[dict]] = None,
    verbose: bool = False,
) -> Dict[str, Benchmark]:
    rng = random.Random(seed)
    out: Dict[str, Benchmark] = {}
    for f in families:
        g_fam = _pick_other(families, f, rng)
        gen = _find(backends, f)
        gate = _find(backends, g_fam)
        name = f"B_cross_{f}_by_{g_fam}"
        out[name] = build_synthetic_benchmark(
            generator=gen, gatekeeper=gate,
            n_items=n_items, name=name,
            seed_examples=seed_examples, verbose=verbose,
        )
    return out


def build_anchor_mixed(
    self_loop: Dict[str, Benchmark],
    anchor: Benchmark,
    fraction: float = 0.30,
    seed: int = 0,
) -> Dict[str, Benchmark]:
    out: Dict[str, Benchmark] = {}
    rng = random.Random(seed)
    for name, bench in self_loop.items():
        mixed = mix_anchor(bench, anchor, fraction=fraction, rng=rng)
        # Rename so downstream grouping can recognize the arm.
        new_name = name.replace("B_self_", f"B_anchor{int(fraction*100)}_")
        mixed.name = new_name
        out[new_name] = mixed
    return out


# ---------------------------------------------------------------------------
# High-level builder: produce every benchmark the pilot evaluates
# ---------------------------------------------------------------------------
def build_all_conditions(
    families: Sequence[str],
    backends: Sequence[LLMBackend],
    n_items: int,
    anchor: Benchmark,
    anchor_fraction: float = 0.30,
    seed: int = 0,
    seed_examples: Optional[Sequence[dict]] = None,
    verbose: bool = False,
) -> Dict[str, Benchmark]:
    """Build all arm benchmarks + the anchor itself (as H0).

    Returns a single flat dict {name -> Benchmark}. Names encode the arm:
        H0_gsm8k                (human anchor)
        B_self_{f}              (self-loop arm)
        B_cross_{f}_by_{g}      (cross-family arm)
        B_anchor30_{f}          (anchor-mixed arm)
    """
    out: Dict[str, Benchmark] = {}
    out[anchor.name] = anchor

    self_loop = build_self_loop(
        families, backends, n_items,
        seed_examples=seed_examples, verbose=verbose,
    )
    out.update(self_loop)

    cross = build_cross_family(
        families, backends, n_items, seed=seed,
        seed_examples=seed_examples, verbose=verbose,
    )
    out.update(cross)

    mixed = build_anchor_mixed(
        self_loop, anchor, fraction=anchor_fraction, seed=seed,
    )
    out.update(mixed)
    return out


# ---------------------------------------------------------------------------
# Arm classification (used by analyze_pilot.py)
# ---------------------------------------------------------------------------
def arm_of(bench_name: str) -> str:
    if bench_name.startswith("H0_"):
        return "human_anchor"
    if bench_name.startswith("B_self_"):
        return "self_loop"
    if bench_name.startswith("B_cross_"):
        return "cross_family"
    if bench_name.startswith("B_anchor"):
        return "anchor_mixed"
    return "unknown"


def generator_of(bench_name: str) -> Optional[str]:
    if bench_name.startswith("B_self_"):
        return bench_name.replace("B_self_", "")
    if bench_name.startswith("B_cross_"):
        # B_cross_F_A_by_F_B
        s = bench_name.replace("B_cross_", "")
        return s.split("_by_")[0]
    if bench_name.startswith("B_anchor"):
        return bench_name.split("_", 2)[-1]   # after B_anchor30_
    if bench_name.startswith("H0_"):
        return "human"
    return None
