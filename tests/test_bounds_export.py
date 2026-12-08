"""The per op rounding model of a CPU compiled program (truestar.bounds, docs/VERIFIER_BOUNDS.md).

Every test here fails on c2971d7e: truestar.bounds does not exist there.
"""

import copy
import json
import os
import re

import numpy as np
import pytest
import torch
import torch.nn as nn

from truestar.bounds import SCHEMA, SCHEMA_VERSION, BoundsError, emulate, rounding_model
from truestar.bounds.rules import all_rule_ids

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _bits(a):
    return np.asarray(a, dtype=np.float32).view(np.uint32)


def _mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4)).eval()


def _conv():
    torch.manual_seed(1)
    return nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 4, 3, stride=2), nn.ReLU(),
                         nn.Flatten(), nn.Linear(36, 5)).eval()


def _replay(doc, cp, x):
    """Compiled bits and the bits re-executed from the JSON text alone."""
    y = cp([x])[0].float().numpy()
    e = emulate(json.loads(json.dumps(doc, allow_nan=False)), [x.numpy()])[0]
    return y, e


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("net", ["mlp", "conv"])
def test_replay_from_the_export_alone_gives_the_compiled_bits(net, dtype):
    g = torch.Generator().manual_seed(2)
    m, x = (_mlp(), torch.randn(3, 8, generator=g)) if net == "mlp" else (_conv(), torch.randn(2, 2, 8, 8, generator=g))
    doc, cp = rounding_model(m, (x,), dtype)
    assert doc["schema"] == SCHEMA and doc["schema_version"] == SCHEMA_VERSION
    assert doc["emulation"] == "exact"
    for scale in (1.0, 1e3, 1e-3):    # other inputs at the same shapes: the model is of the program
        xs = x * scale
        y, e = _replay(doc, cp, xs)
        assert np.array_equal(_bits(y), _bits(e)), (net, dtype, scale)


def test_every_entry_names_rules_that_exist_and_agree():
    sem = open(os.path.join(ROOT, "docs", "SEMANTICS.md"), encoding="utf-8").read()
    present = set(re.findall(r"SEM-[A-Z0-9_]+-\d+", sem))
    missing = [r for r in all_rule_ids() if r not in present]
    assert not missing, missing
    for m, x in ((_mlp(), torch.randn(3, 8)), (_conv(), torch.randn(2, 2, 8, 8))):
        doc, _ = rounding_model(m, (x,))
        for st in doc["steps"]:
            for o in st["ops"]:
                assert o["rules"], (st["index"], o["op"])
                for c in o["rule_checks"]:
                    assert c["verdict"] != "differs", c
        checked = {c["rule"] for st in doc["steps"] for o in st["ops"] for c in o["rule_checks"]
                   if c["verdict"] == "consistent"}
        assert {"SEM-LINEAR-4", "SEM-RELU-2"} <= checked
    doc, _ = rounding_model(_conv(), (torch.randn(2, 2, 8, 8),))
    conv = [st for st in doc["steps"] for o in st["ops"] if o["op"] == "conv2d"]
    assert conv and all(st["summary"]["reductions"][0]["chain"] == 3 for st in conv)


def test_the_export_carries_the_rounding_that_decides_the_bits():
    # a model with a float32 accumulator instead of the stated float64 one gives other bits on wide
    # range inputs: the replay above is a test of the stated rounding, not of a tautology
    torch.manual_seed(3)
    m = nn.Sequential(nn.Linear(256, 4)).eval()
    x = torch.randn(4, 256) * torch.logspace(-4, 4, 256)
    doc, cp = rounding_model(m, (x,))
    y, e = _replay(doc, cp, x)
    assert np.array_equal(_bits(y), _bits(e))
    bad = copy.deepcopy(doc)
    n_red = 0
    for st in bad["steps"]:
        for n in st.get("nodes", []):
            if n["kind"] == "reduce":
                n["accumulator"] = "float32"
                n_red += 1
    assert n_red == 1
    e32 = emulate(bad, [x.numpy()])[0]
    assert not np.array_equal(_bits(y), _bits(e32))


def test_policy_invariant_sums_export_as_order_free():
    torch.manual_seed(4)

    class M(nn.Module):
        def forward(self, x):
            return torch.softmax(x, -1).sum(-1) + nn.functional.layer_norm(x, (x.shape[-1],)).sum(-1)

    x = torch.randn(3, 33) * 10
    doc, cp = rounding_model(M(), (x,), policy_invariant=True)
    kinds = {n["op"] for st in doc["steps"] for n in st.get("nodes", []) if n["kind"] == "reduce"}
    assert "osum" in kinds
    rules = {c["rule"]: c["verdict"] for st in doc["steps"] for o in st["ops"] for c in o["rule_checks"]}
    assert rules.get("SEM-OSUM-1") == "consistent"
    y, e = _replay(doc, cp, x)
    assert np.array_equal(_bits(y), _bits(e))


def test_a_native_function_with_a_symbolic_size():
    import truestar
    from truestar import Tensor, ops
    from truestar.bounds import export_rounding_model
    from truestar.bounds.rounding import float64_contract
    from truestar.compiler import CompiledExecutor

    g = torch.Generator().manual_seed(0)
    w, b = torch.randn(16, 8, generator=g), torch.randn(8, generator=g)
    with float64_contract():     # the contract the model states: the program compiles under it
        ex = CompiledExecutor("cpu", "float32")

        @truestar.native(executor=ex)
        def layer(x: Tensor["B", 16], w: Tensor[16, 8], b: Tensor[8]) -> Tensor["B"]:
            y = ops.relu(x @ w + b) * 2.0
            return ops.sum(y * y, dim=1) / 3.0 + ops.sqrt(ops.abs(ops.sum(y, dim=1)))

        for B in (5, 9):
            x = torch.randn(B, 16, generator=g) * 100
            y = layer(x, w, b)
            doc = export_rounding_model(ex.last, [x, w, b])
            assert doc["symbols"] and doc["emulation"] == "exact"
            assert doc["kernel_contract"]["cpu_acc"] == "float64"
            e = emulate(json.loads(json.dumps(doc)), [x.numpy(), w.numpy(), b.numpy()])[0]
            assert np.array_equal(_bits(y.numpy()), _bits(e))


def test_a_program_under_the_float32_contract_is_refused(monkeypatch):
    """Since 0.3.1 the CPU executor's default contraction contract accumulates in float32 with one
    fused multiply add per product; the model states the float64 one, so it refuses rather than state
    a model the bits do not follow."""
    import truestar
    from truestar import Tensor
    from truestar.bounds import export_rounding_model
    from truestar.compiler import CompiledExecutor

    monkeypatch.setenv("TRUESTAR_CPU_ACC", "float32")
    ex = CompiledExecutor("cpu", "float32")

    @truestar.native(executor=ex)
    def mm(x: Tensor[3, 16], w: Tensor[16, 8]) -> Tensor[3, 8]:
        return x @ w

    x, w = torch.randn(3, 16), torch.randn(16, 8)
    mm(x, w)
    with pytest.raises(BoundsError, match="TS2143.*float32 contraction contract"):
        export_rounding_model(ex.last, [x, w])


def test_tanh_is_marked_bounded_not_exact():
    class M(nn.Module):
        def forward(self, x):
            return torch.tanh(x * 3.0)

    x = torch.linspace(-4, 4, 257).reshape(1, -1)
    doc, cp = rounding_model(M(), (x,))
    assert doc["emulation"] == "bounded"
    y, e = _replay(doc, cp, x)
    ulps = np.abs(_bits(y).astype(np.int64) - _bits(e).astype(np.int64))
    assert ulps.max() <= 4


def test_export_refuses_a_program_not_compiled_for_the_cpu():
    from truestar.bounds import export_rounding_model

    class Opts:
        device = "cuda"

    class Fake:
        opts = Opts()

    with pytest.raises(BoundsError, match="TS2143"):
        export_rounding_model(Fake(), [torch.zeros(1)])


def test_cli_export_writes_and_replays(tmp_path):
    import subprocess
    import sys
    src = os.path.join(ROOT, "src")
    p = subprocess.run([sys.executable, "-m", "truestar", "bounds", "export",
                        os.path.join(ROOT, "examples", "bounds_mlp.py"), "-o", str(tmp_path / "m.json"),
                        "--format", "agent"], capture_output=True, text=True, cwd=tmp_path,
                       env=dict(os.environ, PYTHONPATH=src), timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    d = json.loads(p.stdout)
    assert d["command"] == "bounds export" and d["status"] == "ok" and d["codes"] == []
    assert d["replay"] == {"ran": True, "elements": 32, "bit_equal": 32, "max_ulps": 0}
    assert d["rule_checks"]["differs"] == 0
    doc = json.load(open(tmp_path / "m.json"))
    assert doc["schema"] == SCHEMA
    p = subprocess.run([sys.executable, "-m", "truestar", "bounds", "export", str(tmp_path / "nope.py"), "-o",
                        str(tmp_path / "x.json"), "--format", "agent"], capture_output=True, text=True,
                       cwd=tmp_path, env=dict(os.environ, PYTHONPATH=src), timeout=300)
    assert p.returncode == 2 and json.loads(p.stdout)["codes"] == ["TS020"]


def test_the_products_of_a_contraction_are_listed_as_exact():
    # the kernel multiplies two float32 values exactly in float64 (SEM-LINEAR-4): the export must not
    # list a float32 rounding of the product a verifier would then add as an error term
    doc, _ = rounding_model(_mlp(), (torch.randn(3, 8),))
    for st in doc["steps"]:
        nodes = st["nodes"]
        for n in nodes:
            if n["kind"] == "reduce" and n["terms"] == "exact_products":
                body = nodes[n["body"]]
                assert body["rounds"] is None and body["math"] == "exact" and body["holds"] == "float64"
        assert not [p for p in st["summary"]["rounding_points"] if p["op"] == "mul"]
        assert "math" not in st["summary"] and st["summary"]["transcendentals"] == "libm"
