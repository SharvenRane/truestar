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


def test_memory_budget_min_needs_recompute_and_dims():
    from truestar.ir.core import IRError
    gp, _ = _lm_step()
    for kw in ({"memory_dims": {"B": 8}}, {"recompute": True}, {"recompute": "mincut", "memory_dims": {"B": 8}}):
        with pytest.raises((ValueError, IRError), match="TS182"):
            compile_program(gp, "cpu", "float32", memory_budget="min", accept_ill_conditioned=True, **kw)
