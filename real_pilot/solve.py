"""Solver inference and accuracy tabulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import pandas as pd

from .backends import LLMBackend, ChatMessage
from .problems import Problem, Benchmark
from .grade import grade_math


_SOLVE_SYSTEM = """\
You are solving a math problem. Reason briefly if you need to, then write
the final answer on its own line in the format:
Answer: <single number>
"""


def solve_one(solver: LLMBackend, problem: Problem,
              temperature: float = 0.0, max_tokens: int = 400) -> dict:
    msgs = [
        ChatMessage("system", _SOLVE_SYSTEM),
        ChatMessage("user", problem.statement),
    ]
    resp = solver.chat(msgs, temperature=temperature, max_tokens=max_tokens)
    correct, info = grade_math(resp, problem.answer)
    return {
        "pid": problem.pid,
        "domain": problem.domain,
        "solver_family": solver.family,
        "solver": solver.model_id,
        "correct": int(correct),
        "pred_raw": info.get("pred_raw"),
        "pred_canon": info.get("pred_canon"),
        "gold": problem.answer,
        "generator_family": problem.metadata.get("generator_family"),
        "gatekeeper_family": problem.metadata.get("gatekeeper_family"),
        "source": problem.metadata.get("source"),
    }


def solve_benchmark(solver: LLMBackend, bench: Benchmark,
                    temperature: float = 0.0, max_tokens: int = 400,
                    verbose: bool = False) -> pd.DataFrame:
    rows = []
    for i, p in enumerate(bench.problems):
        r = solve_one(solver, p, temperature=temperature, max_tokens=max_tokens)
        r["benchmark"] = bench.name
        rows.append(r)
        if verbose and (i + 1) % 25 == 0:
            print(f"[solve:{solver.family}/{bench.name}] {i+1}/{len(bench)}")
    return pd.DataFrame(rows)


def evaluate_all_solvers(
    solvers: Sequence[LLMBackend],
    bench: Benchmark,
    temperature: float = 0.0,
    verbose: bool = False,
) -> pd.DataFrame:
    frames = [
        solve_benchmark(s, bench, temperature=temperature, verbose=verbose)
        for s in solvers
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
