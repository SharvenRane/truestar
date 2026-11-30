"""TS015: an ill conditioned module is told apart from a wrong backend (pytorch 204362).

abs(x) / x.mean(1) with a mean near zero amplifies every rounding: a correct float32 CPU run is off
by about 2e-2. That is a property of the formula, so check reports SUSPECT with TS015 (still a
finding, exit code nonzero) instead of DIVERGENT TS010. A broken op must stay DIVERGENT, in an ill
conditioned module and in a well conditioned one.
"""

import os
import subprocess
import sys

import torch
from torch import nn

import truestar
from truestar.compare import DIVERGENT, SUSPECT
from truestar.testing import OpFault


class AbsOverMean(nn.Module):
    def forward(self, x):
        return torch.abs(x) / x.mean(dim=1, keepdim=True)


def _cancelling_input(mean: float = 4e-7) -> torch.Tensor:
    """[1, 64, 1, 64] float32 values of size about 1 whose mean over dim 1 is close to `mean`."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 64, 1, 64, generator=g, dtype=torch.float64)
    return (x - x.mean(dim=1, keepdim=True) + mean).float()


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(32, 5)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def _cpu(rep):
    return next(r for r in rep.results if r.backend.name == "cpu")


def test_ill_conditioned_expression_is_suspect_not_divergent():
    rep = truestar.check(AbsOverMean(), _cancelling_input(), backends=["cpu"])
    cpu = _cpu(rep)
    fd = cpu.first_divergent
    assert fd is not None and fd.isolated.rel_err > 1e-3, rep.to_text()  # well over 1e-4
    assert cpu.status == SUSPECT, rep.to_text()
    assert "TS015" in cpu.codes and "TS010" not in cpu.codes and "TS011" not in cpu.codes, rep.to_text()
    ill = fd.ill_conditioned
    assert ill is not None and ill["amplification"] > 1e4, rep.to_text()
    assert ill["own_rel_err"] <= ill["factor"] * ill["perturbed_rel_err"]
    assert "TS015 first ill conditioned module" in rep.to_text()
    # the mean of cancelling values is ill conditioned as an op too: no correct op is blamed
    assert cpu.first_divergent_op is None, rep.to_text()
    assert cpu.as_dict()["layers"][0]["ill_conditioned"]["amplification"] == ill["amplification"]


def test_ill_conditioned_finding_still_exits_nonzero(tmp_path):
    model = tmp_path / "model.py"
    model.write_text(
        "import torch, torch.nn as nn\n"
        "class AbsOverMean(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return torch.abs(x) / x.mean(dim=1, keepdim=True)\n"
        "def get_model():\n"
        "    return AbsOverMean()\n"
        "def get_inputs():\n"
        "    g = torch.Generator().manual_seed(0)\n"
        "    x = torch.randn(1, 64, 1, 64, generator=g, dtype=torch.float64)\n"
        "    return (x - x.mean(dim=1, keepdim=True) + 4e-7).float()\n",
        encoding="utf-8")
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=src)
    p = subprocess.run([sys.executable, "-m", "truestar", "check", str(model), "--backends", "cpu",
                        "--repro-dir", str(tmp_path / "r")],
                       capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert p.returncode != 0, p.stdout + p.stderr
    assert "TS015" in p.stdout and "TS010" not in p.stdout, p.stdout + p.stderr


def test_broken_op_in_ill_conditioned_module_stays_divergent():
    with OpFault("aten.div.Tensor", "cpu", amount=0.5, skip_float64=True) as fault:
        rep = truestar.check(AbsOverMean(), _cancelling_input(), backends=["cpu"])
    assert fault.hits > 0
    cpu = _cpu(rep)
    assert cpu.status == DIVERGENT, rep.to_text()
    assert "TS010" in cpu.codes and "TS015" not in cpu.codes, rep.to_text()
    assert cpu.first_divergent.ill_conditioned is None
    assert cpu.first_divergent_op is not None and cpu.first_divergent_op.op == "aten.div.Tensor"


def test_broken_op_in_well_conditioned_module_stays_divergent():
    torch.manual_seed(0)
    with OpFault("aten.addmm.default", "cpu", amount=0.5, skip_float64=True):
        rep = truestar.check(MLP(), torch.randn(8, 16), backends=["cpu"])
    cpu = _cpu(rep)
    assert cpu.status == DIVERGENT, rep.to_text()
    assert "TS010" in cpu.codes and "TS015" not in cpu.codes, rep.to_text()
    assert all(l.ill_conditioned is None for l in cpu.layers)


def test_small_fault_in_well_conditioned_module_is_not_called_ill_conditioned():
    """1e-3 is over the float32 threshold but far over what one rounding moves a Linear by."""
    torch.manual_seed(0)
    with OpFault("aten.addmm.default", "cpu", amount=1e-3, skip_float64=True):
        rep = truestar.check(MLP(), torch.randn(8, 16), backends=["cpu"])
    cpu = _cpu(rep)
    assert cpu.status != "ok" and "TS015" not in cpu.codes, rep.to_text()
    assert ("TS010" in cpu.codes or "TS011" in cpu.codes), rep.to_text()


def test_clean_model_runs_no_conditioning_test():
    torch.manual_seed(0)
    rep = truestar.check(MLP(), torch.randn(8, 16), backends=["cpu"])
    cpu = _cpu(rep)
    assert cpu.status == "ok" and all(l.ill_conditioned is None for l in cpu.layers)


class Bf16Prod(nn.Module):
    """A product of 1000 values in bfloat16 (pytorch 204679). Its inputs are exact in bfloat16, and
    a correct kernel accumulates in float32, so the result is well conditioned for the arithmetic
    a correct kernel uses, although moving each input by one bfloat16 rounding would move it by
    about 10%."""

    def __init__(self):
        super().__init__()
        self.register_buffer("dtype_tag", torch.zeros(1, dtype=torch.bfloat16))

    def forward(self, x):
        return torch.prod(x, dim=0, keepdim=True)


def test_wrong_bfloat16_prod_is_not_called_ill_conditioned():
    x = torch.full((1000,), 1 + 2 ** -7, dtype=torch.float64)
    with OpFault("aten.prod.dim_int", "cpu", amount=-0.3, skip_float64=True) as fault:
        rep = truestar.check(Bf16Prod(), x, backends=["cpu"])
    assert fault.hits > 0
    cpu = _cpu(rep)
    assert cpu.status == DIVERGENT, rep.to_text()
    assert "TS010" in cpu.codes and "TS015" not in cpu.codes, rep.to_text()
