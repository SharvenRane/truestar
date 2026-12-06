"""build_train_step(monitor=False) (docs/MEMORY.md, Training steps without gradient monitoring): no
gradient norm, the loss alone checked for non finite values, the new params and state with the bits
of the monitored step, and on CUDA no stored weight gradient."""

import copy

import pytest
import torch
import torch.nn as nn
from torch.export import Dim

from truestar import ir, train as T
from truestar.compiler import compile_program
from truestar.ir.core import IRError, eval_dim, symbol


def _setup(width=64, batch=8):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(width, 4 * width), nn.Tanh(), nn.Linear(4 * width, width)).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, width),), dynamic_shapes=({0: Dim("B", max=256)},))
    return model, prog


def _inputs(step, batch, device):
    g = torch.Generator().manual_seed(1)
    out = []
    for v in step.program.inputs:
        if v.name in step.initial:
            t = step.initial[v.name].clone()
        elif v.name == "lr":
            t = torch.tensor(1e-3, dtype=torch.float64)
        else:
            t = torch.randn(tuple(eval_dim(d, {symbol("B"): batch}) for d in v.type.shape), generator=g)
        out.append(t.to(device, torch.float32) if t.dtype.is_floating_point else t.to(device))
    return out


def test_monitor_off_needs_no_scaler_and_no_clip():
    model, prog = _setup()
    with pytest.raises(IRError, match="monitor=False needs scaler=None and clip_grad_norm=None"):
        T.build_train_step(prog, T.MSE(), T.SGD(1e-3), params=model, monitor=False, clip_grad_norm=1.0)


def _run(device, batch, width=64):
    model, prog = _setup(width)
    got = {}
    for mon in (True, False):
        step = T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9), params=model, monitor=mon)
        cp = compile_program(step.program, device, "float32", **({"graphs": "off"} if device == "cuda" else {}))
        ins = _inputs(step, batch, device)
        cp([t.clone() for t in ins])
        got[mon] = (cp, step, ins, [t.clone() for t in cp([t.clone() for t in ins])])
    return got


def test_monitor_off_keeps_the_bits_of_the_monitored_step_cpu():
    got = _run("cpu", 8)
    on, off = got[True][3], got[False][3]
    assert torch.isnan(off[1]) and not torch.isnan(on[1])
    assert torch.equal(on[0], off[0]) and not bool(off[2])
    assert all(torch.equal(a, b) for a, b in zip(on[3:], off[3:]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_monitor_off_stores_no_weight_gradient_cuda():
    got = _run("cuda", 64, width=512)
    on, off = got[True][3], got[False][3]
    assert torch.equal(on[0], off[0]) and all(torch.equal(a, b) for a, b in zip(on[3:], off[3:]))

    def peak(cp, ins):
        x = [t.clone() for t in ins]
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        o = cp(x, donate=True)
        torch.cuda.synchronize()
        p = torch.cuda.max_memory_allocated() - base
        del o
        return p
    wbytes = 512 * 2048 * 4                     # one weight gradient, 4 MiB
    p_on, p_off = peak(got[True][0], got[True][2]), peak(got[False][0], got[False][2])
    assert p_on >= 2 * wbytes                  # the monitored step stores both weight gradients
    assert p_off < p_on - 1.5 * wbytes, (p_on, p_off)    # neither is stored
