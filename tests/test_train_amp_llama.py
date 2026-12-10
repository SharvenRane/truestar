"""The mixed precision llama step of scripts/bench_train_amp.py passes its checked first call on CUDA.

2026-11-28: its bfloat16 AdamW step failed TS1480 on a development branch (blocks.0.n2.weight_new, relative
error 0.00196 against a derived bar of 0.000755) where a development branch passed (worst ratio 0.25). The
bar is never loosened here: the step must meet it. Fixed by the stable mixed precision bar (random
neighbour evaluations and the root mean square bar, compiler/runtime.py _mixed_bars); the fused head
is the default again and these tests run with it.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))


@pytest.mark.parametrize("opt", ["adamw", "sgd"])
def test_llama_bf16_step_passes_its_first_call_check(opt):
    import bench_train_amp as BA
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    model, ex, data, tloss, _ = BA.make_case("llama")
    g = torch.Generator().manual_seed(1)
    x, y = (t.cuda() for t in data(g))
    ts = BA.TruestarStep(model, ex, tloss, torch.bfloat16, graph=False, opt=opt)
    loss = float(ts(x, y))           # the checked first call raises ProgramMismatchError on a miss
    assert loss == loss and abs(loss) < 1e3
    assert float(ts(x, y)) < loss + 1.0


def _grads_via_sgd(model, ex, tloss, x, y, lce: str, monkeypatch):
    """Each param's gradient from one compiled bfloat16 step of SGD at lr 1 (w - w_new), float64."""
    import copy
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    monkeypatch.setenv("TRUESTAR_LINEAR_CROSS_ENTROPY", lce)
    prog = ir.import_module(copy.deepcopy(model).eval(), (ex,), dynamic_shapes=({0: Dim("B", max=64)},))
    step = T.build_train_step(prog, tloss, T.SGD(1.0), params=model, amp=T.AutocastPolicy.cuda(torch.bfloat16))
    cs = CompiledTrainStep(step, "cuda", verify="off")
    before = {n: t.double().cpu() for n, t in cs.params().items()}
    cs(x, y, lr=1.0)
    torch.cuda.synchronize()
    return {n: before[n] - t.double().cpu() for n, t in cs.params().items()}


def test_fused_head_gradients_are_as_close_to_float64_as_the_unfused_head(monkeypatch):
    """Per param, the bfloat16 step's gradient with linear_cross_entropy is no further from torch's
    float64 gradient than the same step with the separate head and loss (TS1480 above: the AdamW step
    failed only with the fused head; SGD's update hides a gradient error behind lr)."""
    import bench_train_amp as BA
    import copy
    import torch.nn.functional as F
    torch.manual_seed(0)
    model, ex, data, tloss, lm_loss = BA.make_case("llama", batch=2)
    g = torch.Generator().manual_seed(1)
    x, y = data(g)
    m64 = copy.deepcopy(model).double()
    lm_loss(m64(x.double()), y).backward()
    want = {n: p.grad for n, p in m64.named_parameters()}
    fused = _grads_via_sgd(model, ex, tloss, x.cuda(), y.cuda(), "1", monkeypatch)
    plain = _grads_via_sgd(model, ex, tloss, x.cuda(), y.cuda(), "0", monkeypatch)

    def rel(a, b):
        return float((a - b).norm() / b.norm().clamp_min(1e-300))
    rows = sorted(((rel(fused[n], want[n]), rel(plain[n], want[n]), n) for n in want if n in fused), reverse=True)
    report = "; ".join(f"{n} fused {a:.2e} plain {b:.2e}" for a, b, n in rows[:8])
    print("GRADS", report)
    assert all(a <= max(2.0 * b, 1e-3) for a, b, _ in rows), report



_NORMS = ("blocks.0.n1.weight_new", "blocks.0.n2.weight_new", "blocks.1.n1.weight_new", "blocks.1.n2.weight_new")


def _llama_step(monkeypatch, opt="adamw"):
    import bench_train_amp as BA
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")      # every first call runs its end to end check
    monkeypatch.delenv("TRUESTAR_LINEAR_CROSS_ENTROPY", raising=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    model, ex, data, tloss, _ = BA.make_case("llama")
    g = torch.Generator().manual_seed(1)
    x, y = (t.cuda() for t in data(g))
    ts = BA.TruestarStep(model, ex, tloss, torch.bfloat16, graph=False, opt=opt)
    assert any(n.op == "linear_cross_entropy" for n in ts.step.program.nodes)    # the fused head, by default
    return ts, x, y


def test_the_norm_weight_bars_are_no_looser_than_their_peers_and_cover_the_fused_step(monkeypatch):
    """The four norm weights of the bfloat16 AdamW step are the same kind of output (lr times about
    the sign of the gradient, a few elements of which cancel to noise). The fused step passes, and
    blocks.0.n2.weight_new (whose bar was 0.000755 against peers at 0.0075) is held to a bar no looser
    than the loosest of its peers, on both the largest element and the root mean square, within
    PEER_SPREAD. Each bar is a sampled maximum (4 x the worst of the round to nearest, toward zero and
    MIXED_SAMPLES random rounding evaluations, seeded by seed and rounding position), so equal peers
    land in either order: measured 2026-12-08 on 0dbf2d33 (weight copies off, its default) over six
    seed sets (the random seeds shifted by 0, 4, ..., 20), blocks.0.n2's bar was over the loosest peer
    in two (0.00785 vs 0.00782, 0.00791 vs 0.00782) and the peers spread 3% (0.00770 to 0.00794);
    with weight copies (the default since 2026-12-08: other rounding positions, the same compiled
    errors) it was over at the default seeds by 0.9% (L40S) and 2.3% (RTX 5070 Ti)."""
    PEER_SPREAD = 1.05
    ts, x, y = _llama_step(monkeypatch)
    ts(x, y)
    cp = ts.cs.cp
    b = {d["output"]: d for d in cp.mixed_bounds if d and d["output"] in _NORMS}
    assert set(b) == set(_NORMS), sorted(b)
    rows = "; ".join(f"{n} err {d['error']:.3g} bar {d['bar']:.3g} rms {d['rms']:.3g} rms_bar {d['rms_bar']:.3g}"
                     for n, d in b.items())
    print("NORMS", rows)
    me = b["blocks.0.n2.weight_new"]
    peers = [d for n, d in b.items() if n != "blocks.0.n2.weight_new"]
    assert me["bar"] <= PEER_SPREAD * max(d["bar"] for d in peers), rows
    assert me["rms_bar"] <= PEER_SPREAD * max(d["rms_bar"] for d in peers), rows
    assert all(d["error"] <= d["bar"] and d["rms"] <= d["rms_bar"] for d in b.values()), rows


def test_a_planted_1e3_error_on_the_norm_weight_is_refused(monkeypatch):
    """A fault after every region check passed: blocks.0.n2.weight_new comes back 1e-3 off on every
    element (relative). Refused (TS1480): its largest element bar covers a sign flip, its root mean
    square bar does not cover an error on every element."""
    from truestar.compiler.runtime import ProgramMismatchError
    ts, x, y = _llama_step(monkeypatch)
    cp = ts.cs.cp
    k = [v.name for v in cp.program.outputs].index("blocks.0.n2.weight_new")
    orig = cp.plan.run

    def planted(*a, **kw):
        outs = orig(*a, **kw)
        outs[k] = outs[k] * (1.0 + 1e-3)
        return outs
    cp.plan.run = planted
    with pytest.raises(ProgramMismatchError, match=r"TS1480[\s\S]*blocks\.0\.n2\.weight_new"):
        ts(x, y)
