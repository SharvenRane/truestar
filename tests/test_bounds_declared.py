"""Declared input ranges prove no overflow (truestar.rangecheck.declared, `truestar range --declare`,
docs/VERIFIER_BOUNDS.md).

Every test here fails on c2971d7e: rangecheck/declared.py does not exist there, and
interval.propagate takes no ``widen`` and records no op without a rule.
"""

import json
import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from truestar.rangecheck.declared import (DeclarationError, declare, load_declaration, op_error,
                                          prove_no_overflow)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(ROOT, "src")


def _mlp():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 8)).eval()
    return m, torch.randn(4, 16)


def test_a_small_range_is_proved_and_the_scope_is_stated():
    m, x = _mlp()
    r = prove_no_overflow(m, (x,), declare((-1, 1)), target="fp16")
    assert r.status == "proved" and r.code is None
    assert r.values == 5 and r.headroom_bits > 10
    assert "declared box [[-1.0, 1.0]]" in r.scope and "Not covered" in r.scope
    assert r.declared["inputs"] == [{"index": 0, "min": -1.0, "max": 1.0}]


def test_the_proof_does_not_use_the_given_input_values():
    # the given inputs fix the shapes only: inputs far outside the box do not change the proof
    m, x = _mlp()
    a = prove_no_overflow(m, (x,), declare((-1, 1)), target="fp16")
    b = prove_no_overflow(m, (x * 1e6,), declare((-1, 1)), target="fp16")
    assert a.status == b.status == "proved" and a.headroom_bits == b.headroom_bits


def test_a_wide_range_is_refused_at_the_named_op():
    m, x = _mlp()
    r = prove_no_overflow(m, (x,), declare((-30000, 30000)), target="fp16")
    assert r.status == "refused" and r.code == "TS2140"
    assert r.op == "linear" and r.headroom_bits < 0 and r.bound > 65504
    assert r.module in ("0", "2", "4") and r.source.startswith("linear.py:")
    r8 = prove_no_overflow(m, (x,), declare((-1000, 1000)), target="fp8-e4m3")
    assert r8.code == "TS2140" and r8.max == 448.0


def test_a_residual_stream_is_refused_at_its_source_line():
    sys.path.insert(0, os.path.join(ROOT, "examples"))
    try:
        from range_model import get_inputs, get_model
    finally:
        sys.path.pop(0)
    r = prove_no_overflow(get_model(), get_inputs(), declare((-1, 1)), target="fp16")
    assert r.code == "TS2140" and r.op == "add" and r.source == "range_model.py:33"
    assert r.module.startswith("blocks.")


def test_a_decomposed_target_checks_the_intermediates_of_a_composite_op():
    class LN(nn.Module):
        def forward(self, x):
            return nn.functional.layer_norm(x, (x.shape[-1],))

    x = torch.randn(2, 32)
    fused = prove_no_overflow(LN(), (x,), declare((-1000, 1000)), target="fp16")
    dec = prove_no_overflow(LN(), (x,), declare((-1000, 1000)), target="webgpu-f16")
    assert fused.status == "proved"
    assert dec.code == "TS2140" and "inside layer_norm" in dec.message


def test_a_divisor_whose_range_holds_zero_is_refused():
    class Inv(nn.Module):
        def forward(self, x):
            return 1.0 / x

    r = prove_no_overflow(Inv(), (torch.ones(3),), declare((-1, 2)), target="fp16")
    assert r.code == "TS2140" and r.bound == float("inf")


def test_an_op_without_an_interval_rule_is_named_not_proved():
    class Rem(nn.Module):
        def forward(self, x):
            return torch.remainder(x, 0.7) + 1.0

    r = prove_no_overflow(Rem(), (torch.ones(3),), declare((-1, 1)), target="fp16")
    assert r.status == "refused" and r.code == "TS2141" and r.op == "remainder"
    assert r.unproven and r.unproven[0]["op"] == "remainder"


def test_rounding_widens_each_interval_by_the_op_model():
    from truestar.rangecheck.formats import get_target

    class N:
        op = "linear"

    e = op_error(N(), get_target("fp16"), [(4, 64)], (4, 8))
    assert 2.0 ** -11 < e < 2.0 ** -11 + 70 * 2.0 ** -24
    N.op = "relu"
    assert op_error(N(), get_target("fp16"), [(4, 64)], (4, 64)) == 0.0


@pytest.mark.parametrize("doc,msg", [
    ({"schema": "nope"}, "schema"),
    ({"schema": "truestar.input_ranges", "version": 2, "inputs": []}, "version"),
    ({"schema": "truestar.input_ranges", "version": 1, "inputs": []}, "non empty"),
    ({"schema": "truestar.input_ranges", "version": 1, "inputs": [{"index": 0, "min": 2, "max": 1}]}, "above"),
    ({"schema": "truestar.input_ranges", "version": 1, "inputs": [{"index": 0, "min": 0, "max": float("inf")}]},
     "finite"),
    ({"schema": "truestar.input_ranges", "version": 1, "inputs": [{"min": 0, "max": 1}]}, "index"),
])
def test_invalid_declarations_are_refused(doc, msg):
    with pytest.raises(DeclarationError, match=msg) as e:
        load_declaration(doc)
    assert "TS2142" in str(e.value)


def test_every_float_input_must_be_declared():
    m, x = _mlp()
    with pytest.raises(DeclarationError, match="no declared range"):
        prove_no_overflow(m, (x,), declare(None), target="fp16")
    with pytest.raises(DeclarationError, match="not inputs of the program"):
        prove_no_overflow(m, (x,), declare(nope=(0, 1)), target="fp16")


def _range(tmp_path, *argv):
    return subprocess.run([sys.executable, "-m", "truestar", "range", *argv, "--format", "agent"],
                          capture_output=True, text=True, cwd=tmp_path, env=dict(os.environ, PYTHONPATH=SRC),
                          timeout=300)


def test_cli_declare_exit_codes(tmp_path):
    model = os.path.join(ROOT, "examples", "bounds_mlp.py")
    p = _range(tmp_path, model, "--declare", os.path.join(ROOT, "examples", "bounds_mlp.ranges.json"))
    assert p.returncode == 0, p.stdout + p.stderr
    d = json.loads(p.stdout)
    assert d["command"] == "range --declare" and d["proof"]["status"] == "proved" and d["codes"] == []
    wide = tmp_path / "wide.json"
    wide.write_text(json.dumps({"schema": "truestar.input_ranges", "version": 1,
                                "inputs": [{"index": 0, "min": -1000, "max": 1000}]}))
    p = _range(tmp_path, model, "--declare", str(wide))
    assert p.returncode == 1, p.stdout + p.stderr
    d = json.loads(p.stdout)
    assert d["codes"] == ["TS2140"] and d["issues"][0]["slug"] == "declared_range_can_overflow"
    assert d["proof"]["op"] == "linear" and d["proof"]["module"] == "4"
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    p = _range(tmp_path, model, "--declare", str(bad))
    assert p.returncode == 2 and json.loads(p.stdout)["codes"] == ["TS2142"]
