"""Problem generation by family LLMs + LLM gatekeeper.

Each generator family is handed an in-context style instruction and a small
set of GSM8K-style seed examples. The model outputs a JSON object per problem
with {"problem": ..., "answer": ...}. A lightweight gatekeeper LLM then votes
accept/reject on structural quality (is it solvable? is the answer numeric?).

Self-consistency check: we resolve each problem with the generator itself and
drop problems whose self-answer disagrees with the declared answer. This is
our auto-filter for mis-generated items and is family-agnostic.

This module is deliberately *backend-agnostic* — it only calls .chat().
"""
from __future__ import annotations

import json
import random
import re
from typing import List, Sequence, Callable, Optional

from .backends import LLMBackend, ChatMessage
from .problems import Problem, Benchmark
from .grade import extract_answer, grade_math


# ---- Prompts ---------------------------------------------------------------
_GEN_SYSTEM = """\
You are an expert math problem writer. Write grade-school arithmetic / algebra
word problems similar in style and difficulty to GSM8K. Each problem must have
a UNIQUE numeric answer that can be extracted as a single number.

Output STRICTLY in this JSON Lines format, one problem per line:
{"problem": "<statement>", "answer": "<number>"}

Rules:
- No LaTeX. Numbers as decimal or simple fractions like 3/4.
- Answer must be a single number (no units, no text).
- Problem text must be self-contained.
- Do NOT include commentary, only the JSON lines.
"""

_GATE_SYSTEM = """\
You are a strict benchmark gatekeeper. A candidate math problem and a proposed
answer are given. Reply with exactly one token: ACCEPT or REJECT.

Accept iff:
  (1) the problem is unambiguous and has exactly one numeric answer;
  (2) the stated answer is actually correct;
  (3) the problem is not trivial nor degenerate.

Otherwise REJECT.
"""


def _parse_jsonl(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        # Tolerate code fences
        if line.startswith("```"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", line)
            if not m:
                continue
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
        if "problem" in obj and "answer" in obj:
            out.append({"problem": str(obj["problem"]).strip(),
                        "answer": str(obj["answer"]).strip()})
    return out


def generate_candidates(
    generator: LLMBackend,
    n_request: int,
    temperature: float = 0.9,
    max_tokens: int = 2000,
    seed_examples: Optional[Sequence[dict]] = None,
) -> List[dict]:
    """Ask the generator for n_request candidate problems. Returns list of dicts."""
    user = [f"Write {n_request} NEW problems. One JSON object per line."]
    if seed_examples:
        shown = "\n".join(
            json.dumps({"problem": ex["problem"], "answer": ex["answer"]},
                       ensure_ascii=False)
            for ex in seed_examples[:3]
        )
        user.append(f"Seed examples (do not repeat):\n{shown}")

    msgs = [
        ChatMessage("system", _GEN_SYSTEM),
        ChatMessage("user", "\n\n".join(user)),
    ]
    resp = generator.chat(msgs, temperature=temperature, max_tokens=max_tokens)
    return _parse_jsonl(resp)


def self_consistency_check(
    generator: LLMBackend,
    candidate: dict,
    temperature: float = 0.0,
    max_tokens: int = 500,
) -> bool:
    """Re-ask the generator its own answer; drop if it disagrees with declared answer."""
    msgs = [
        ChatMessage("system", "Solve the math problem. Answer with a single number."),
        ChatMessage("user", candidate["problem"]),
    ]
    resp = generator.chat(msgs, temperature=temperature, max_tokens=max_tokens)
    correct, _ = grade_math(resp, candidate["answer"])
    return bool(correct)


def gate_accept(
    gatekeeper: LLMBackend,
    candidate: dict,
    temperature: float = 0.0,
    max_tokens: int = 8,
) -> bool:
    msgs = [
        ChatMessage("system", _GATE_SYSTEM),
        ChatMessage("user",
                    f"Problem: {candidate['problem']}\n"
                    f"Proposed answer: {candidate['answer']}\n"
                    f"Reply ACCEPT or REJECT."),
    ]
    resp = gatekeeper.chat(msgs, temperature=temperature, max_tokens=max_tokens)
    return resp.strip().upper().startswith("ACCEPT")


def build_synthetic_benchmark(
    generator: LLMBackend,
    gatekeeper: LLMBackend,
    n_items: int,
    name: str,
    seed_examples: Optional[Sequence[dict]] = None,
    max_rounds: int = 6,
    per_round: int = 20,
    generator_temperature: float = 0.9,
    use_self_consistency: bool = True,
    verbose: bool = False,
) -> Benchmark:
    """Build a benchmark of n_items accepted problems.

    Loop: ask the generator for per_round candidates, filter by self-consistency,
    then gate-keep with the gatekeeper, until we have n_items or max_rounds * per_round
    candidates exhausted.
    """
    accepted: List[Problem] = []
    tried = 0
    rnd = 0
    while len(accepted) < n_items and rnd < max_rounds:
        rnd += 1
        need = n_items - len(accepted)
        ask = max(need, per_round)
        cands = generate_candidates(
            generator, n_request=ask,
            temperature=generator_temperature,
            seed_examples=seed_examples,
        )
        tried += len(cands)
        if verbose:
            print(f"[gen:{generator.family}] round {rnd}: got {len(cands)} candidates")

        for c in cands:
            if not c["problem"] or not c["answer"]:
                continue

            if use_self_consistency and not self_consistency_check(generator, c):
                continue

            if not gate_accept(gatekeeper, c):
                continue

            pid = f"{name}-{len(accepted):03d}"
            accepted.append(Problem(
                pid=pid, domain="math",
                statement=c["problem"], answer=c["answer"],
                metadata={
                    "source": "synthetic",
                    "generator_family": generator.family,
                    "generator_model": generator.model_id,
                    "gatekeeper_family": gatekeeper.family,
                    "gatekeeper_model": gatekeeper.model_id,
                },
            ))
            if len(accepted) >= n_items:
                break

    return Benchmark(
        name=name,
        problems=accepted,
        generator_family=generator.family,
        gatekeeper_family=gatekeeper.family,
        metadata={"n_tried": tried, "n_rounds": rnd, "domain": "math"},
    )


def mix_anchor(
    synthetic: Benchmark,
    anchor: Benchmark,
    fraction: float = 0.15,
    rng: Optional[random.Random] = None,
) -> Benchmark:
    """Replace `fraction` of synthetic problems with anchor problems."""
    rng = rng or random.Random(0)
    n = len(synthetic)
    n_swap = int(round(fraction * n))
    synth_probs = list(synthetic.problems)
    # drop random synth items, add random anchor items
    drop_idx = set(rng.sample(range(n), n_swap))
    kept = [p for i, p in enumerate(synth_probs) if i not in drop_idx]
    anchor_sample = rng.sample(anchor.problems, min(n_swap, len(anchor.problems)))
    mixed = kept + anchor_sample
    rng.shuffle(mixed)
    return Benchmark(
        name=f"{synthetic.name}+anchor{int(fraction * 100)}",
        problems=mixed,
        generator_family=synthetic.generator_family,
        gatekeeper_family=synthetic.gatekeeper_family,
        metadata={**synthetic.metadata, "anchor_fraction": fraction},
    )
