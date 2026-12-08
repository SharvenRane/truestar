"""The docs/SEMANTICS.md rules an exported rounding model entry is checked against.

Each IR op a compiled CPU step covers names the rule ids that state its summation and rounding
(``rules_for``). The rounding model itself is derived from the kernel IR the step runs
(bounds/rounding.py); ``check_rules`` then compares what was derived with what each rule says
(``consistent``, ``differs`` with the reason, or ``not_checked`` for a rule whose statement this
module does not test). A table of ids is the cross reference, never the source of the model.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

HALF = ("float16", "bfloat16")

# IR op -> (rule ids in float32, rule ids in float16 and bfloat16)
_RULES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "linear": (("SEM-LINEAR-4",), ("SEM-MATMUL-6",)),
    "matmul": (("SEM-MATMUL-4", "SEM-MATMUL-5"), ("SEM-MATMUL-6",)),
    "conv2d": (("SEM-CONV2D-5",), ("SEM-CONV2D-5", "SEM-ELEM-8")),
    "relu": (("SEM-RELU-2",), ("SEM-RELU-2",)),
    "add": (("SEM-ELEM-5", "SEM-ELEM-6"), ("SEM-ELEM-8",)),
    "sub": (("SEM-ELEM-5", "SEM-ELEM-6"), ("SEM-ELEM-8",)),
    "mul": (("SEM-ELEM-5", "SEM-ELEM-6"), ("SEM-ELEM-8",)),
    "div": (("SEM-ELEM-5", "SEM-ELEM-6"), ("SEM-ELEM-8",)),
    "neg": (("SEM-ELEM-5",), ("SEM-ELEM-8",)),
    "sqrt": (("SEM-ELEM-5", "SEM-SQRT-1"), ("SEM-ELEM-8", "SEM-SQRT-1")),
    "abs": (("SEM-ABS-2",), ("SEM-ABS-2",)),
    "clamp": (("SEM-CLAMP-2",), ("SEM-CLAMP-2",)),
    "maximum": (("SEM-MAXIMUM-2",), ("SEM-MAXIMUM-2",)),
    "minimum": (("SEM-MAXIMUM-2",), ("SEM-MAXIMUM-2",)),
    "where": (("SEM-WHERE-2",), ("SEM-WHERE-2",)),
    "frozen": (("SEM-FROZEN-1",), ("SEM-FROZEN-1",)),
    "cast": (("SEM-CAST-5", "SEM-CAST-6"), ("SEM-CAST-5",)),
    "sum": (("SEM-SUM-3",), ("SEM-SUM-7",)),
    "mean": (("SEM-MEAN-3",), ("SEM-MEAN-3",)),
    "amax": (("SEM-AMAX-4",), ("SEM-AMAX-4",)),
    "amin": (("SEM-AMAX-4",), ("SEM-AMAX-4",)),
    "softmax": (("SEM-SOFTMAX-3",), ("SEM-SOFTMAX-3",)),
    "log_softmax": (("SEM-LOG_SOFTMAX-2",), ("SEM-LOG_SOFTMAX-2",)),
    "layer_norm": (("SEM-LAYER_NORM-3",), ("SEM-LAYER_NORM-3",)),
    "rms_norm": (("SEM-RMS_NORM-3",), ("SEM-RMS_NORM-3",)),
    "group_norm": (("SEM-GROUP_NORM-3",), ("SEM-GROUP_NORM-3",)),
    "batch_norm": (("SEM-BATCH_NORM-4",), ("SEM-BATCH_NORM-4",)),
    "attention": (("SEM-ATTENTION-6",), ("SEM-ATTENTION-6",)),
    "max_pool2d": (("SEM-MAX_POOL2D-5",), ("SEM-MAX_POOL2D-5",)),
    "avg_pool2d": (("SEM-AVG_POOL2D-3",), ("SEM-AVG_POOL2D-3",)),
    "adaptive_avg_pool2d": (("SEM-ADAPTIVE_AVG_POOL2D-3",), ("SEM-ADAPTIVE_AVG_POOL2D-3",)),
    "reshape": (("SEM-RESHAPE-1", "SEM-INDEXING-1"), ("SEM-RESHAPE-1", "SEM-INDEXING-1")),
    "permute": (("SEM-PERMUTE-1", "SEM-INDEXING-1"), ("SEM-PERMUTE-1", "SEM-INDEXING-1")),
    "expand": (("SEM-INDEXING-1",), ("SEM-INDEXING-1",)),
    "select": (("SEM-INDEXING-1",), ("SEM-INDEXING-1",)),
    "slice": (("SEM-SUBSCRIPT-2", "SEM-INDEXING-1"), ("SEM-SUBSCRIPT-2", "SEM-INDEXING-1")),
    "cat": (("SEM-CAT-1", "SEM-INDEXING-1"), ("SEM-CAT-1", "SEM-INDEXING-1")),
}
for _op in ("exp", "expm1", "log", "tanh", "sigmoid", "silu", "gelu", "erf", "cos", "sin", "rsqrt"):
    _RULES[_op] = (("SEM-ELEM-9",), ("SEM-ELEM-8", "SEM-ELEM-9"))

INPUT_RULE = "SEM-GEN-4"          # float inputs are cast to the executor dtype at call time
ORDER_FREE_RULE = "SEM-OSUM-1"    # a sum rewritten into an order free sum (policy_invariant)
CONTRACTIONS = ("linear", "matmul", "conv2d")


def all_rule_ids() -> List[str]:
    """Every rule id the table can name, sorted (tests/test_bounds_export.py checks each exists in
    docs/SEMANTICS.md).

    Returns:
        A sorted list of rule id strings.
    """
    ids = {INPUT_RULE, ORDER_FREE_RULE}
    for f32, half in _RULES.values():
        ids.update(f32)
        ids.update(half)
    return sorted(ids)


def rules_for(op: str, dtype: str, order_free: bool = False) -> List[str]:
    """The SEMANTICS.md rule ids that state how the compiled CPU executor computes ``op``.

    Args:
        op: the IR op name (``linear``, ``relu``, ``sum``, ...).
        dtype: the executor dtype, "float32", "float16" or "bfloat16".
        order_free: True when the step's sums were rewritten into order free sums.

    Returns:
        A list of rule ids, empty when no rule covers the op.
    """
    pair = _RULES.get(op)
    ids = [] if pair is None else list(pair[1] if dtype in HALF else pair[0])
    if order_free and op in ("sum", "softmax", "layer_norm", "mean"):
        ids = [ORDER_FREE_RULE] + [i for i in ids if i not in ("SEM-SUM-3", "SEM-SUM-7")]
    return ids


def _narrowings(summary: Dict[str, Any]) -> List[List[str]]:
    return [o["narrowings_after_last_reduce"] for o in summary["outputs"]]


def check_rule(rule: str, op: str, summary: Dict[str, Any], dtype: str) -> Tuple[str, str]:
    """Compare one rule's statement with a kernel step's derived summary.

    Args:
        rule: the rule id.
        op: the IR op it was named for.
        summary: the step summary bounds/rounding.py derives (reductions, roundings per output).
        dtype: the executor dtype.

    Returns:
        (verdict, reason): verdict "consistent", "differs" or "not_checked"; reason says why.
    """
    want_store = ["float32"] if dtype == "float32" else ["float32", dtype]
    sums = [r for r in summary["reductions"] if r["op"] == "sum"]
    if rule in ("SEM-MATMUL-4", "SEM-LINEAR-4", "SEM-CONV2D-5", "SEM-MATMUL-6", "SEM-SUM-3", "SEM-SUM-7"):
        if not sums:
            return "differs", "the step has no float64 index order sum"
        bad = [r for r in sums if r["accumulator"] != "float64" or r["order"] != "index_increasing"
               or r["start"] != "+0.0"]
        if bad:
            return "differs", f"sum over {bad[0]['axis']} accumulates in {bad[0]['accumulator']}"
        if op in CONTRACTIONS:
            top = [r for r in sums if r["depth"] == 0]
            if any(r["terms"] != "exact_products" and r.get("nested") is None for r in top):
                return "differs", "a top level sum adds rounded products"
            if rule == "SEM-CONV2D-5" and not any(r.get("chain", 1) == 3 for r in top):
                return "differs", "conv2d is not three nested float64 sums (channel, kernel row, kernel column)"
        for nar in _narrowings(summary):
            if nar[:len(want_store)] != want_store:
                return "differs", f"the sum is rounded to {nar} before its store, the rule says {want_store}"
        return "consistent", f"float64 sum in index order from +0.0, then rounded to {' then '.join(want_store)}"
    if rule == ORDER_FREE_RULE:
        if any(r["op"] == "osum" for r in summary["reductions"]):
            return "consistent", "the sum is an order free integer grid sum rounded once"
        return "differs", "no order free sum in the step"
    if rule == "SEM-MEAN-3":
        if sums and all(r["accumulator"] == "float64" for r in sums):
            return "consistent", "float64 sum rounded, then divided and rounded again"
        return "differs", "no float64 sum"
    if rule == "SEM-RELU-2":
        if summary.get("relu_nodes", 0) > 0:
            return "consistent", "IEEE maximum with +0.0, no rounding"
        return "differs", "no maximum with +0.0 in the step"
    if rule in ("SEM-ELEM-5", "SEM-ELEM-6") and dtype == "float32":
        sr = summary.get("single_rounding") or {}
        if not sr.get("checked"):
            return "not_checked", "no float32 arithmetic node under this op"
        if sr.get("bad"):
            return "differs", f"nodes {sr['bad']} round more than once or are not rounded at their store"
        return "consistent", "each float32 +, -, *, / and sqrt is rounded to float32 once"
    if rule in ("SEM-ELEM-9",):
        if summary.get("libm_nodes", 0) > 0 or summary.get("transcendentals") == "round_once":
            return "consistent", "platform libm (bounded, not correctly rounded)"
        return "not_checked", "no transcendental node found under this op"
    return "not_checked", "this rule is cross checked by tests/conformance only"
