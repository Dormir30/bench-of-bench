"""Answer extraction and grading.

Math grading uses sympy where possible, falling back to exact string match
with numeric normalization. This matches GSM8K/MATH conventions where the
gold answer is a single number or simple expression.

The grader returns 0 / 1 (binary correctness) and an optional info dict.
"""
from __future__ import annotations

import re
from typing import Tuple

# sympy is optional. Fall back gracefully if not installed.
try:
    import sympy as sp
    _HAS_SYMPY = True
except ImportError:    # pragma: no cover
    sp = None
    _HAS_SYMPY = False


_BOX_RE   = re.compile(r"\\boxed\s*\{\s*([^{}]+?)\s*\}")
_ANS_RE   = re.compile(r"(?:final\s*answer|answer|result)\s*[:=]\s*([^\n]+)", re.I)
_HASH_RE  = re.compile(r"####\s*([^\s]+)")
_LAST_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?(?:e[+-]?\d+)?")


def extract_answer(text: str) -> str:
    """Extract a candidate answer string from a solver response.

    Priority: \\boxed{…} > '#### x' > 'Answer: x' > last numeric token > whole text.
    """
    text = text.strip()

    m = _BOX_RE.search(text)
    if m:
        return m.group(1).strip()

    m = _HASH_RE.search(text)
    if m:
        return m.group(1).strip()

    m = _ANS_RE.search(text)
    if m:
        s = m.group(1).strip().rstrip(".")
        # If the 'Answer: ...' line holds a number, prefer that.
        nm = _LAST_NUM.search(s)
        return nm.group(0) if nm else s

    nums = _LAST_NUM.findall(text)
    if nums:
        return nums[-1]

    return text


def _canon(x: str) -> str:
    """Canonicalize a numeric string: strip commas / $ / trailing dots."""
    return x.replace(",", "").replace("$", "").strip().rstrip(".")


def grade_math(pred: str, gold: str) -> Tuple[int, dict]:
    """Return (0/1, info_dict) for a math answer."""
    pred_ans = extract_answer(pred)
    pred_can = _canon(pred_ans)
    gold_can = _canon(gold)

    info = {"pred_raw": pred_ans, "pred_canon": pred_can, "gold_canon": gold_can}

    if pred_can == gold_can:
        return 1, {**info, "mode": "string"}

    try:
        if float(pred_can) == float(gold_can):
            return 1, {**info, "mode": "float"}
    except (ValueError, TypeError):
        pass

    if _HAS_SYMPY:
        try:
            p = sp.nsimplify(sp.sympify(pred_can))
            g = sp.nsimplify(sp.sympify(gold_can))
            if sp.simplify(p - g) == 0:
                return 1, {**info, "mode": "sympy"}
        except Exception:      # noqa: BLE001
            pass

    return 0, {**info, "mode": "none"}
