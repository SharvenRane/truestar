"""AutocastPolicy.low_result_ops: batch norm of a 16 bit input computes in float32 and stores its result
in the 16 bit dtype, as torch.autocast on CUDA does (AutocastPolicy.cuda, TRUESTAR_BN_LOW_RESULT).

The activation after the norm (relu, max pool, residual add) and the gradients flowing back through
them are then 16 bit, half the bytes of the float32 policy. The result is rounded once, so a step
still checks against float64 with the bars derived from the declared dtypes."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.ir.core import IRError


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(8)
        self.c2 = nn.Conv2d(8, 8, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(8)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        a = nn.functional.max_pool2d(torch.relu(self.b1(self.c1(x))), 3, 2, 1)
        b = torch.relu(self.b2(self.c2(a)) + a)
        return self.fc(b.mean((2, 3)))


def _prog():
    torch.manual_seed(0)
    model = _Net().eval()
    with torch.no_grad():
        for bn in (model.b1, model.b2):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, 16, 16),), dynamic_shapes=({0: Dim("B", max=64)},))
    return model, prog


def _dtypes(prog, op):
    return [n.output.type.dtype for n in prog.nodes if n.op == op]


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_cuda_policy_rounds_the_batch_norm_result_once(dt, monkeypatch):
    monkeypatch.delenv("TRUESTAR_BN_LOW_RESULT", raising=False)
    pol = T.AutocastPolicy.cuda(dt)
    assert pol.low_result_ops == frozenset({"batch_norm"})
    assert pol.config()["low_result_ops"] == ["batch_norm"]
    _, prog = _prog()
    out = T.amp.autocast(prog, pol)
    assert _dtypes(out, "batch_norm") == [torch.float32, torch.float32]     # computed in float32
    assert _dtypes(out, "relu") == [dt, dt] and _dtypes(out, "max_pool2d") == [dt]
    for n in out.nodes:
        if n.op == "batch_norm":
            readers = [m for m in out.nodes if n.output in m.inputs]
            assert [(m.op, m.output.type.dtype) for m in readers] == [("cast", dt)]


def test_switch_off_keeps_the_float32_result(monkeypatch):
    monkeypatch.setenv("TRUESTAR_BN_LOW_RESULT", "0")
    pol = T.AutocastPolicy.cuda(torch.bfloat16)
    assert pol.low_result_ops == frozenset() and "low_result_ops" not in pol.config()
    _, prog = _prog()
    out = T.amp.autocast(prog, pol)
    assert _dtypes(out, "relu") == [torch.float32, torch.float32]


def test_a_low_result_op_must_run_in_float32():
    with pytest.raises(IRError, match="low_result_ops"):
        T.AutocastPolicy(torch.bfloat16, low_result_ops=frozenset({"batch_norm"}))


def test_a_float32_input_keeps_a_float32_result():
    """Only a 16 bit input is rounded back: a float32 program under the policy is unchanged."""
    _, prog = _prog()
    pol = T.AutocastPolicy(torch.bfloat16, low_ops=frozenset(), fp32_ops=frozenset({"batch_norm"}),
                           low_result_ops=frozenset({"batch_norm"}))
    out = T.amp.autocast(prog, pol)
    assert _dtypes(out, "relu") == [torch.float32, torch.float32]


def test_the_backward_through_relu_and_pool_is_16_bit(monkeypatch):
    """The training step's gradients of the relu and max pool are bfloat16 (were float32)."""
    monkeypatch.delenv("TRUESTAR_BN_LOW_RESULT", raising=False)
    model, prog = _prog()
    st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(1e-2, momentum=0.9), params=model,
                            amp=T.AutocastPolicy.cuda(torch.bfloat16))
    assert _dtypes(st.program, "max_pool2d_grad") == [torch.bfloat16]
    wh = [n for n in st.program.nodes if n.op == "where" and n.output.name.startswith("d_") and n.output.type.rank == 4]
    assert wh and all(n.output.type.dtype == torch.bfloat16 for n in wh)


@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_the_step_matches_float64_within_its_derived_bars(opt, monkeypatch):
    """Three checked steps (every kernel and the end to end check against float64) on the CPU
    compiled executor, and on CUDA when present."""
    pytest.importorskip("numba")
    from truestar.train.compiled import CompiledTrainStep
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    monkeypatch.delenv("TRUESTAR_BN_LOW_RESULT", raising=False)
    model, prog = _prog()
    o = T.SGD(1e-2, momentum=0.9) if opt == "sgd" else T.AdamW(1e-2, weight_decay=0.01)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() and torch.cuda.device_count() > 0 else [])
    for dev in devices:
        st = T.build_train_step(prog, T.CrossEntropy(), o, params=model, amp=T.AutocastPolicy.cuda(torch.bfloat16))
        cs = CompiledTrainStep(st, dev, verify="all")
        g = torch.Generator().manual_seed(1)
        for _ in range(3):
            x, y = torch.randn(8, 3, 16, 16, generator=g), torch.randint(0, 4, (8,), generator=g)
            loss = cs(x.to(dev), y.to(dev), lr=1e-2)[0]
            assert torch.isfinite(loss)
        bounds = [d for d in (cs.cp.mixed_bounds or []) if d]
        assert all(d["error"] <= d["bar"] and d["rms"] <= d["rms_bar"] for d in bounds)
