"""Recompute of a value held over the peak only through views of it (compiler/recompute.py,
_alias_candidates): the attention input projection of a transformer layer writes one buffer that
reshapes, permutes and selects split into q, k and v; the attention backward reads those views. The
planner used to offer no candidate for it, so a training step of a small transformer LM was refused
(TS420) at half its peak. Now it fits, and the gradients are bitwise those of the step without
recompute."""

import copy
import os
import sys

import pytest
import torch
from torch.export import Dim

from truestar import ir, train as T
from truestar.compiler import compile_program

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bench_memory as BM  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def _x3_recompute_schedule(monkeypatch):
    """The float32 attention backward under x3 products stores its score gradients by default
    (compiler/attention_bwd.py, x3_stores): a workspace of heads x T x T floats inside the library
    step that no recompute lowers, 192 KiB at B=8 here, which puts the floor of this small LM over
    half its peak. These tests are about recomputing the projection under its views, so they keep
    the x3 recompute schedule; the planner counts the stored workspace either way."""
    monkeypatch.setenv("TRUESTAR_ATTENTION_X3_STORED", "0")


def _lm_step():
    torch.manual_seed(0)
    model = BM.LM(d=64, layers=2, vocab=128).eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32, 64),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    params = [dict(model.named_parameters())[n].detach() for n in names]
    return gp, params


@pytest.mark.parametrize("dev", DEVICES)
def test_half_the_peak_fits_by_recomputing_the_projection_under_its_views_with_the_same_bits(dev):
    gp, params = _lm_step()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8, 32, 64, generator=g).to(dev)
    y = torch.randint(0, 128, (8, 32), generator=g).to(dev)
    inputs = [x, y] + [p.to(dev) for p in params]
    base = compile_program(gp, dev, "float32", accept_ill_conditioned=True, graphs="off")
    mp0 = base.memory_plan({"B": 8})
    budget = mp0.resident_bytes + int(0.5 * mp0.peak_bytes)
    cp = compile_program(gp, dev, "float32", memory_budget=budget, memory_dims={"B": 8}, recompute=True,
                         accept_ill_conditioned=True, graphs="off")
    assert cp.memory_plan({"B": 8}).peak_bytes <= 0.5 * mp0.peak_bytes
    assert any("in_proj" in (r["value"] + r["source"]) or "linear" in r["ops"] for r in cp.recompute_report)
    ref = base(inputs)
    for _ in range(2):           # the first call is a check run (TS421), the second is not
        got = cp(inputs)
        assert len(got) == len(ref)
        assert all(torch.equal(a, b) for a, b in zip(got, ref))


@pytest.mark.parametrize("dev", DEVICES)
def test_memory_budget_min_recomputes_to_the_floor_with_the_same_bits(dev):
    """memory_budget="min": the pass runs until nothing more lowers the peak and that total is the
    budget. On the small LM it is below the plan at a 50% budget, the lowest share of ten that fits
    (43% of the peak without recompute on the CPU, 46% on CUDA with its allocation rounding)."""
    gp, params = _lm_step()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8, 32, 64, generator=g).to(dev)
    y = torch.randint(0, 128, (8, 32), generator=g).to(dev)
    inputs = [x, y] + [p.to(dev) for p in params]
    base = compile_program(gp, dev, "float32", accept_ill_conditioned=True, graphs="off")
    mp0 = base.memory_plan({"B": 8})
    cp = compile_program(gp, dev, "float32", memory_budget="min", memory_dims={"B": 8}, recompute=True,
                         accept_ill_conditioned=True, graphs="off")
    mp = cp.memory_plan({"B": 8})
    half = compile_program(gp, dev, "float32", memory_budget=mp0.resident_bytes + int(0.5 * mp0.peak_bytes),
                           memory_dims={"B": 8}, recompute=True, accept_ill_conditioned=True, graphs="off")
    assert mp.peak_bytes < half.memory_plan({"B": 8}).peak_bytes < 0.5 * mp0.peak_bytes
    assert cp.memory_budget == mp.total_bytes
    ref = base(inputs)
    for _ in range(2):
        got = cp(inputs)
        assert all(torch.equal(a, b) for a, b in zip(got, ref))


def _mlp_train_step():
    """A deep MLP trained by SGD with momentum and no monitor: its params and state (16 MiB) are half
    its stored activations (32 MiB of tanh outputs at B=2048). The pass recomputes activations down to
    the end of a call that keeps its inputs, where every new param and momentum sits beside the old
    ones: a peak no recompute lowers."""
    torch.manual_seed(0)
    layers = []
    for _ in range(8):
        layers += [torch.nn.Linear(512, 512), torch.nn.Tanh()]
    model = torch.nn.Sequential(*layers).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 512),), dynamic_shapes=({0: Dim("B", max=4096)},))
    st = T.build_train_step(prog, T.MSE(), T.SGD(1e-2, momentum=0.9), params=model, monitor=False)
    g = torch.Generator().manual_seed(2)
    data = [torch.randn(2048, 512, generator=g), torch.randn(2048, 512, generator=g)]
    inputs = []
    for v in st.program.inputs:
        if v.name in st.initial:
            inputs.append(st.initial[v.name].clone())
        elif v.name == "lr":
            inputs.append(torch.tensor(1e-2))
        else:
            inputs.append(data.pop(0))
    assert not data
    return st, inputs


@pytest.mark.parametrize("dev", DEVICES)
def test_memory_budget_min_goes_on_to_the_peak_of_a_donated_call_with_the_same_bits(dev, monkeypatch):
    """memory_budget="min" (recompute.apply_recompute, floor): after the floor of a call that keeps its
    inputs, the pass lowers the peak of a call that donates them, never raising the first. Here the
    first floor is the end of the step, so the pass used to stop with half the activations stored. On
    the CPU every weight is updated after all of its gradients, so both walks end at the gradients and
    the first part already recomputes every activation: there the floor must only change nothing."""
    from truestar.compiler import recompute as RC
    st, inputs = _mlp_train_step()
    inputs = [t.to(dev) for t in inputs]
    kw = dict(memory_budget="min", memory_dims={"B": 2048}, recompute=True, accept_ill_conditioned=True,
              graphs="off")
    cp = compile_program(st.program, dev, "float32", **kw)
    orig = RC.apply_recompute
    monkeypatch.setattr(RC, "apply_recompute", lambda *a, **k: orig(*a, **dict(k, floor=False)))
    old = compile_program(st.program, dev, "float32", **kw)
    monkeypatch.setattr(RC, "apply_recompute", orig)
    kept, kept_old = cp.memory_plan({"B": 2048}), old.memory_plan({"B": 2048})
    don, don_old = cp.memory_plan({"B": 2048}, donate=True), old.memory_plan({"B": 2048}, donate=True)
    assert kept.peak_bytes <= kept_old.peak_bytes
    assert cp.memory_budget == kept.total_bytes
    assert don.peak_bytes <= don_old.peak_bytes
    if dev == "cuda":            # each weight updated in the epilogue of its gradient kernel
        assert len(cp.recompute_report) > len(old.recompute_report)
        assert don.peak_bytes < 0.75 * don_old.peak_bytes, (don.peak_bytes, don_old.peak_bytes)
    base = compile_program(st.program, dev, "float32", accept_ill_conditioned=True, graphs="off")
    ref = base([t.clone() for t in inputs])

    def bits(t):           # grad_norm is NaN without the monitor: compare the stored bytes
        return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)

    for _ in range(2):           # the first call is a check run (TS421), the second is not
        got = cp([t.clone() for t in inputs], donate=True)
        assert len(got) == len(ref)
        assert all(a.dtype == b.dtype and torch.equal(bits(a), bits(b)) for a, b in zip(got, ref))


def test_memory_budget_min_needs_recompute_and_dims():
    from truestar.ir.core import IRError
    gp, _ = _lm_step()
    for kw in ({"memory_dims": {"B": 8}}, {"recompute": True}, {"recompute": "mincut", "memory_dims": {"B": 8}}):
        with pytest.raises((ValueError, IRError), match="TS182"):
            compile_program(gp, "cpu", "float32", memory_budget="min", accept_ill_conditioned=True, **kw)
