"""float32 attention products as three float16 tensor core products (TRUESTAR_ATTENTION_F32=x3, the
default on CUDA; compiler/attention_bwd.py ``_x3``, kernel/triton_backend.py X3_SOURCE).

* backward and compiled forward within the float32 bar of float64, every call the same bits;
* operands far outside float16's range (1e30 and 1e-30 scaled heads) still match float64: the power
  of two scaling keeps every split part in range (without it the high parts overflow to inf);
* a row's gradients do not depend on the other rows of its batch (batch invariance);
* TRUESTAR_ATTENTION_F32=ieee keeps the FMA kernels (and their stored schedule).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from truestar.compiler import attention_bwd as AB
from truestar.ir.attention_grad import reference_grad

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")
BAR = 2e-6      # the float32 bar of tests/test_attention_grad.py


def _qkvd(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=g, dtype=torch.float64) for _ in range(4)]


def _rel(a, b):
    return float((a.double() - b).norm() / b.norm())


def test_precision_follows_the_switch_only(monkeypatch):
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    assert AB.precision(torch.float32, False) == "x3"
    assert AB.precision(torch.float32, True) == "tf32"
    assert AB.precision(torch.bfloat16, False) == "ieee"
    monkeypatch.delenv("TRUESTAR_ATTENTION_X3_STORED", raising=False)
    assert AB.stores_ds(torch.float32, 1024, prec="x3")          # x3 stores the score gradients too
    assert not AB.stores_ds(torch.float32, AB.X3_DS_MAX_T + 1, prec="x3")
    monkeypatch.setenv("TRUESTAR_ATTENTION_X3_STORED", "0")       # the x3 recompute schedule
    assert not AB.stores_ds(torch.float32, 1024, prec="x3")
    monkeypatch.delenv("TRUESTAR_ATTENTION_X3_STORED")
    monkeypatch.setenv("TRUESTAR_ATTENTION_F32", "ieee")
    assert AB.precision(torch.float32, False) == "ieee"
    assert AB.stores_ds(torch.float32, 1024)


@gpu
@pytest.mark.parametrize("T_,D,causal", [(1024, 64, True), (333, 128, True), (257, 64, False), (96, 80, False)])
def test_x3_backward_against_float64_and_bitwise(monkeypatch, T_, D, causal):
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    q, k, v, do = _qkvd((2, 2, T_, D), seed=T_ + D)
    scale = 1.0 / math.sqrt(D)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    s = (q @ k.transpose(-1, -2)) * scale
    if causal:
        s = s.masked_fill(torch.ones(T_, T_, dtype=torch.bool).triu(1), -math.inf)
    lse = torch.logsumexp(s, -1).float().cuda()
    dev = [t.float().cuda() for t in (q, k, v, o, do)]
    want = reference_grad(q, k, v, do, scale, causal)
    for kw in ({}, {"lse": lse}):
        got = AB.attention_grad(*dev, scale, causal, **kw)
        assert torch.equal(got, AB.attention_grad(*dev, scale, causal, **kw))
        for a, b in zip(got.cpu(), want):
            assert _rel(a, b) < BAR, (kw.keys(), _rel(a, b))


@gpu
@pytest.mark.parametrize("mag", [1e34, 1e-34, 1e30, 1e-30, 3e4])
def test_x3_backward_outside_the_float16_range(monkeypatch, mag):
    """Heads scaled far outside float16 (the high parts overflow or vanish without the power of two
    scaling): still within the bar of float64. Scores stay O(1): q is scaled by mag, k by 1 / mag."""
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    q, k, v, do = _qkvd((1, 2, 200, 64), seed=3)
    q, k = q * mag, k / mag
    scale = 0.125
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
    got = AB.attention_grad(*(t.float().cuda() for t in (q, k, v, o, do)), scale, True)
    assert torch.isfinite(got).all()
    for a, b in zip(got.cpu(), reference_grad(q, k, v, do, scale, True)):
        assert _rel(a, b) < BAR, _rel(a, b)


@gpu
def test_x3_backward_is_batch_invariant(monkeypatch):
    """Row 0's gradients have the same bits alone and next to rows of very different magnitude."""
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    q, k, v, do = (t.float().cuda() for t in _qkvd((4, 2, 300, 64), seed=11))
    big = [t.clone() for t in (q, k, v, do)]
    for t in big:
        t[1:] *= 1e6
    def grads(q, k, v, do):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).contiguous()
        return AB.attention_grad(q, k, v, o, do, 0.125, True)
    alone = grads(*(t[:1].contiguous() for t in (q, k, v, do)))
    mixed = grads(*big)
    assert torch.equal(alone[:, :1], mixed[:, :1])


@gpu
def test_ieee_switch_keeps_the_fma_kernels(monkeypatch):
    q, k, v, do = (t.float().cuda() for t in _qkvd((1, 2, 256, 64), seed=4))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).contiguous()
    monkeypatch.setenv("TRUESTAR_ATTENTION_F32", "ieee")
    ieee = AB.attention_grad(q, k, v, o, do, 0.125, True)
    monkeypatch.setenv("TRUESTAR_ATTENTION_F32", "x3")
    x3 = AB.attention_grad(q, k, v, o, do, 0.125, True)
    assert not torch.equal(ieee, x3)        # two summation contracts
    want = reference_grad(*(t.double().cpu() for t in (q, k, v, do)), 0.125, True)
    for g in (ieee, x3):
        for a, b in zip(g.cpu(), want):
            assert _rel(a, b) < BAR


def _attention_program(T_, D, causal):
    from torch import nn

    from truestar import ir

    class Attn(nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return ir.import_module(Attn(), tuple(torch.zeros((2, 2, T_, D)) for _ in range(3)))


def _x3_kernels(cp) -> int:
    """Kernels of the program compiled with the split float32 products (kernel option f32_x3)."""
    n = 0
    for _, st in cp.plan.all_steps():
        opts = getattr(getattr(st, "ck", None), "opts", None)
        n += bool(isinstance(opts, dict) and opts.get("f32_x3"))
    return n


@gpu
@pytest.mark.parametrize("causal", [True, False])
def test_x3_compiled_forward_checked_against_float64(monkeypatch, causal):
    """The compiled float32 forward runs the split products (its kernel is compiled with f32_x3, the
    source calls _ts_mml and _ts_x3) and passes its float64 first call check; with
    TRUESTAR_ATTENTION_F32=ieee it does not split."""
    from truestar.compiler import compile_program
    q, k, v, _ = _qkvd((2, 2, 300, 64), seed=7)
    want = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    for mode in ("x3", "ieee"):
        monkeypatch.setenv("TRUESTAR_ATTENTION_F32", mode)
        cp = compile_program(_attention_program(300, 64, causal), "cuda", "float32")
        got = cp([t.float().cuda() for t in (q, k, v)])[0]
        assert torch.equal(got, cp([t.float().cuda() for t in (q, k, v)])[0])
        assert _rel(got.cpu(), want) < BAR, (mode, _rel(got.cpu(), want))
        assert (_x3_kernels(cp) > 0) == (mode == "x3"), mode


def test_x3_forward_source_and_blocks():
    """Code generation (no GPU): an x3 float32 attention calls the split product helpers and takes the
    x3 launch blocks (32 key blocks; one stage above head dim 64); without f32_x3 it keeps tl.dot."""
    from truestar.kernel import ir as KI
    from truestar.kernel import rocm_cases
    from truestar.kernel import triton_backend as tb
    for D in (64, 128):
        k, _ = rocm_cases._attention("float32", D, S=1024, causal=True)
        ck, _, _ = KI.canonicalize(k)
        src, p = tb.generate(ck, {"f32_x3": True})
        assert "_ts_mml(" in src and "_ts_x3u(" in src and getattr(p, "x3", False)
        cfg = tb._attention_default(p, {"s0": 1024})
        assert cfg["BN"] == 32 and (cfg["num_stages"] == 1) == (D > 64), cfg
        src0, p0 = tb.generate(ck, {})
        assert "_ts_x3u(" not in src0 and not getattr(p0, "x3", False)


def test_backward_precision_has_the_forward_gates(monkeypatch):
    """The backward keeps IEEE products where the forward does: in the same bits
    modes (same_bits or portable tensor cores: ``portable``) and on a ROCm build of torch."""
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    assert AB.precision(torch.float32, False) == "x3"
    assert AB.precision(torch.float32, False, portable=True) == "ieee"
    assert AB.stores_ds(torch.float32, 1024, prec=AB.precision(torch.float32, False, portable=True))
    monkeypatch.setattr(torch.version, "hip", "7.1")
    assert AB.precision(torch.float32, False) == "ieee"
    assert AB.precision(torch.bfloat16, False) == "ieee"


@gpu
@pytest.mark.parametrize("opt", ["same_bits", "portable_tensor_cores", None])
def test_compiled_backward_follows_the_program_mode(monkeypatch, opt):
    """A float32 attention gradient compiled in a same bits mode runs the IEEE backward; the default
    program runs x3 (the backward read only the dtype and TF32)."""
    from truestar import ir
    from truestar.compiler import compile_program
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    seen = []
    real = AB.precision

    def spy(dtype, tf32, portable=False):
        r = real(dtype, tf32, portable)
        seen.append(r)
        return r
    monkeypatch.setattr(AB, "precision", spy)
    prog = _attention_program(128, 64, True)
    gp = ir.grad(prog, [x.name for x in prog.inputs], seed="input")
    kw = {opt: True} if opt else {}
    cp = compile_program(gp, "cuda", "float32", **kw)
    q, k, v, do = (t.float().cuda() for t in _qkvd((2, 2, 128, 64), seed=21))
    got = cp([q, k, v, do])
    assert all(torch.isfinite(t).all() for t in got)
    want = "x3" if opt is None else "ieee"
    assert seen and set(seen) == {want}, (opt, seen)


@gpu
@pytest.mark.parametrize("mag", [1e34, 1e-34])
def test_x3_compiled_forward_outside_the_float16_range(monkeypatch, mag):
    """The compiled forward with q x mag, k / mag (scores O(1)): finite and within the bar (the two
    scalings are combined as exponents before the multiply)."""
    from truestar.compiler import compile_program
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    q, k, v, _ = _qkvd((2, 2, 200, 64), seed=8)
    q, k = q * mag, k / mag
    want = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    cp = compile_program(_attention_program(200, 64, True), "cuda", "float32")
    got = cp([t.float().cuda() for t in (q, k, v)])[0]
    assert torch.isfinite(got).all()
    assert _rel(got.cpu(), want) < BAR, _rel(got.cpu(), want)


@gpu
@pytest.mark.parametrize("D", [64, 128])
def test_x3_one_sign_gradients_stay_near_ieee(monkeypatch, D):
    """One sign q, k, v and dO (every product positive): the tensor core truncates its chained
    partial sums, and the cancellation in ds = p (dp - delta) amplifies a drift toward zero. The head
    dim long products are summed over parts of 16 and joined by IEEE adds (_kdot), and dp and delta
    are taken against the head's first value row (attention_bwd._vctr), so dp's split product sums
    terms of both signs: its mean drift of about -1.8e-7 relative against an unbiased delta made dq
    2.5x and 2.2x the IEEE kernels' error at D 64 and 128 on an L40S and an A10G; centered, 0.29x and
    0.39x (2026-12-09). Random signs stay at or below IEEE (see the backward test above)."""
    g = torch.Generator().manual_seed(0)
    q, k, v, do = (torch.randn((1, 2, 2048, D), generator=g, dtype=torch.float64).abs() for _ in range(4))
    scale = D ** -0.5
    want = [t.cuda() for t in reference_grad(*(t.cuda() for t in (q, k, v, do)), scale, False)]
    o = F.scaled_dot_product_attention(q, k, v, scale=scale).float().cuda()
    args = [t.float().cuda() for t in (q, k, v)] + [o, do.float().cuda()]
    err = {}
    for mode in ("ieee", "x3"):
        monkeypatch.setenv("TRUESTAR_ATTENTION_F32", mode)
        got = AB.attention_grad(*args, scale, False)
        err[mode] = [float((a.double() - b).abs().max() / b.abs().max()) for a, b in zip(got, want)]
    for name, e3, ei in zip(("dq", "dk", "dv"), err["x3"], err["ieee"]):
        assert e3 <= 2.0 * ei, (name, e3, ei)
