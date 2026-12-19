"""The HF top 80 probe (scripts/hf_top_coverage.py) records a type no probe can build as stage "impossible"
with its reason, apart from the types that fail; read from the script's source (importing it lowers the
process priority and sets torch's thread count)."""

import ast
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPT = os.path.join(ROOT, "scripts", "hf_top_coverage.py")


def _literal(name):
    tree = ast.parse(open(SCRIPT, encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {SCRIPT}")


def test_deepseek_v41_is_recorded_impossible_with_its_reason():
    rows = _literal("IMPOSSIBLE")
    assert set(rows) == {"deepseek_v41"}
    why = rows["deepseek_v41"]
    for fact in ("no auto_map", "no modeling file", "tilelang", "CUDA", "2026-12-16"):
        assert fact in why, fact
    top = [r["type"] for r in json.load(open(os.path.join(ROOT, "scripts", "data", "hf_top_types_2026-11-29.json"),
                                              encoding="utf-8"))["types"]][:80]
    assert set(rows) <= set(top)
    src = open(SCRIPT, encoding="utf-8").read()
    assert '"stage": "impossible"' in src
    doc = open(os.path.join(ROOT, "docs", "MODEL_COVERAGE.md"), encoding="utf-8").read()
    assert "deepseek_v41: impossible to build" in doc
