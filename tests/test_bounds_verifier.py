"""Interval certification of a ReLU MLP with the exported rounding model (truestar.bounds.verifier,
docs/VERIFIER_BOUNDS.md).

Every test here fails on c2971d7e: truestar.bounds does not exist there.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

from truestar.bounds import BoundsError, rounding_model
from truestar.bounds.verifier import (boundary_points, certified, certify, input_box, layers_from_model,
                                      propagate, radius)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


@pytest.fixture(scope="module")
def net():
    sys.path.insert(0, os.path.join(ROOT, "examples"))
    try:
        from bounds_mlp import get_inputs, get_model
    finally:
        sys.path.pop(0)
    m, x = get_model(), get_inputs()
    doc, cp = rounding_model(m, (x,))
    B = x.shape[0]

    def run(pts):
        out = []
        for i in range(0, len(pts), B):
            n = min(B, len(pts) - i)
            chunk = np.zeros((B, pts.shape[1]), np.float32)
            chunk[:n] = pts[i:i + n]
            out.append(cp([torch.from_numpy(chunk)])[0].numpy()[:n])
        return np.concatenate(out)

    return doc, x.numpy(), run


def test_layers_are_read_from_the_rounding_model(net):
    doc, x, _ = net
    layers = layers_from_model(doc)
    assert [ly.K for ly in layers] == [8, 32, 32]
    assert [ly.relu for ly in layers] == [True, True, False]
    assert all(ly.narrowings == ["float32"] and ly.accumulator == "float64" for ly in layers)


def test_compiled_outputs_lie_inside_the_exact_intervals(net):
    doc, x, run = net
    res = certify(doc, x, eps=(0.0, 1e-4, 1e-2), run=run, n_random=48)
    assert res.samples > 8 * 3 * 4 * 256       # corners (2^8) and random points per centre and radius
    assert res.outside == 0 and res.generic_outside == 0
    assert res.bit_exact_at_0 == 1.0          # at eps 0 the exact interval is the compiled value itself


def test_exact_intervals_are_tighter_than_the_generic_model(net):
    doc, x, _ = net
    layers = layers_from_model(doc)
    for eps in (0.0, 1e-4, 1e-3, 1e-2):
        lo_e, hi_e = propagate(layers, *input_box(x, eps), model="exact")
        lo_g, hi_g = propagate(layers, *input_box(x, eps), model="generic")
        assert np.all(lo_g <= lo_e) and np.all(hi_e <= hi_g)
        assert (hi_g - lo_g).mean() > (hi_e - lo_e).mean()
    assert np.all(radius(layers, x, "exact") >= radius(layers, x, "generic"))


def test_near_the_boundary_the_exact_model_certifies_where_the_generic_one_cannot(net):
    doc, x, run = net
    layers = layers_from_model(doc)
    pts = boundary_points(layers, x[0], x[1], (1e-5, 1e-6, 1e-7))
    assert certified(layers, pts, 0.0, "exact").all()
    assert not certified(layers, pts, 0.0, "generic").any()
    res = certify(doc, x, eps=(0.0,), run=run, n_random=4, boundary=(1e-5, 1e-6))
    assert [b["certified_exact"] for b in res.boundary] == [True, True]
    assert [b["certified_generic"] for b in res.boundary] == [False, False]
    assert res.outside == 0


def test_certify_refuses_a_network_that_is_not_linear_and_relu():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 2)).eval()
    doc, _ = rounding_model(m, (torch.randn(2, 4),))
    with pytest.raises(BoundsError, match="TS2146"):
        layers_from_model(doc)
    doc16, _ = rounding_model(nn.Sequential(nn.Linear(4, 2)).eval(), (torch.randn(2, 4),), "float16")
    with pytest.raises(BoundsError, match="TS2146"):
        layers_from_model(doc16)


def test_cli_certify_agent_json(tmp_path):
    p = subprocess.run([sys.executable, "-m", "truestar", "bounds", "certify",
                        os.path.join(ROOT, "examples", "bounds_mlp.py"), "--eps", "0,1e-3", "--samples", "16",
                        "--format", "agent"], capture_output=True, text=True, cwd=tmp_path,
                       env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src")), timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    d = json.loads(p.stdout)
    assert d["command"] == "bounds certify" and d["outside"] == 0 and d["codes"] == []
    assert len(d["rows"]) == 8 and d["bit_exact_at_0"] == 1.0
    assert any(b["certified_exact"] and not b["certified_generic"] for b in d["boundary"])
