"""scripts/moe_routed_bench.py: its default run is quotable by the bench gate (enough rounds)."""

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as BS  # noqa: E402


def _rounds_default():
    tree = ast.parse(open(os.path.join(SCRIPTS, "moe_routed_bench.py")).read())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"
                and node.args and getattr(node.args[0], "value", None) == "--rounds"):
            kw = {k.arg: k.value for k in node.keywords}
            return ast.unparse(kw["default"])
    raise AssertionError("no --rounds argument")


def test_moe_bench_default_rounds_is_the_gate_minimum():
    """Its default was 3, under benchspec.MIN_ROUNDS (5): every default run came out PROVISIONAL."""
    d = _rounds_default()
    assert d == "BS.MIN_ROUNDS" or int(d) >= BS.MIN_ROUNDS, d
