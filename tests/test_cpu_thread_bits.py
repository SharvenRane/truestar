"""CPU results have the same bits at 1, 2 and 4 torch threads (the CPU promise: the same output bits
at any thread count), for every CPU path that computed a matrix product or a long sum in torch,
whose MKL or OpenMP splitting follows torch's thread count.

One case per site, each the function a compiled program's CPU step calls (compiler/runtime.py
INDEX_IMPLS) or a compiled program itself, at shapes large enough that the libraries split the work
between threads. Sites whose torch products only feed the float64 checks (references and error
bounds: serve/paged.reference, kvquant's bound and reference, quant/native.reference as a check,
compiler/conv_winograd.error_bound, kernel/gemmproject) do not set an output bit and are not here."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

THREADS = (1, 2, 4)


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().contiguous().cpu()
    if t.is_floating_point():
        return t.view({8: torch.int64, 4: torch.int32, 2: torch.int16}[t.element_size()])
    return t


def _at_threads(fn):
    """fn() at each torch thread count, as lists of tensors."""
    n0 = torch.get_num_threads()
    got = {}
    try:
        for th in THREADS:
            torch.set_num_threads(th)
            out = fn()
            got[th] = [o for o in (out if isinstance(out, (list, tuple)) else [out]) if isinstance(o, torch.Tensor)]
    finally:
        torch.set_num_threads(n0)
    return got


def _same_bits(got, what):
    for th in THREADS[1:]:
        assert len(got[th]) == len(got[1])
        for i, (a, b) in enumerate(zip(got[1], got[th])):
            assert a.shape == b.shape and a.dtype == b.dtype, (what, th, i)
            assert torch.equal(_bits(a), _bits(b)), f"{what}: output {i} differs between 1 and {th} torch threads"


def _rand(shape, seed, dtype=torch.float32, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float64) * scale).to(dtype)


class _Attn(nn.Module):
    def __init__(self, causal):
        super().__init__()
        self.causal = causal

    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)


@pytest.mark.parametrize("shape", [(2, 4, 320, 64), (1, 1, 1024, 64)])
@pytest.mark.parametrize("causal", [False, True])
def test_compiled_attention_backward(causal, shape):
    """attention_grad on the CPU (compiler/attention_bwd._blocked_torch, the default CPU backward of
    attention): a compiled gradient program of scaled dot product attention."""
    from truestar import ir
    from truestar.compiler import compile_program
    xs = [_rand(shape, s, torch.float64) for s in range(3)]
    prog = ir.import_module(_Attn(causal), tuple(xs))
    g = ir.grad(prog, [v.name for v in prog.inputs], seed="ones")
    assert g.op_counts().get("attention_grad") == 1
    cp = compile_program(g, "cpu", "float32")
    ins = [x.float() for x in xs]
    _same_bits(_at_threads(lambda: cp(ins)), "attention_grad")


@pytest.mark.parametrize("shape", [(2, 4, 200, 64), (1, 1, 1500, 64)])
def test_attention_backward_blocks(shape):
    """compiler/attention_bwd.attention_grad on CPU tensors directly (the IndexStep's call), with and
    without the forward's log sum exp."""
    from truestar.compiler.attention_bwd import attention_grad
    q, k, v, do = (_rand(shape, s) for s in range(4))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    lse = torch.logsumexp((q @ k.transpose(-1, -2)) * 0.125 + torch.full(shape[2:3] * 2, float("-inf")).triu(1), -1)
    _same_bits(_at_threads(lambda: [attention_grad(q, k, v, o, do, 0.125, True),
                                    attention_grad(q, k, v, o, do, 0.125, True, lse=lse)]), "attention_grad blocks")


@pytest.mark.parametrize("bias", [False, True])
def test_linear_cross_entropy_loss_and_bias_gradient_long_batch(bias):
    """compiler/fused_ce.linear_cross_entropy: the loss sum and db over a long batch (tens of
    thousands of rows), the sums a thread split could cut differently."""
    from truestar.compiler import fused_ce as FC
    n, c, d = 40000, 10, 32
    x, w = _rand((n, d), 1), _rand((c, d), 2, scale=0.2)
    b = _rand((c,), 3) if bias else None
    t = torch.randint(0, c, (n,), generator=torch.Generator().manual_seed(4))
    for red in ("mean", "sum"):
        _same_bits(_at_threads(lambda: FC.linear_cross_entropy(x, w, b, t, red, -100, grads=True)),
                   f"linear_cross_entropy {red}")


def _linattn_inputs(rule, B, H, T):
    dk = dv = 64
    q, k = _rand((B, T, H, dk), 1, scale=0.3), _rand((B, T, H, dk), 2, scale=0.3)
    v = _rand((B, T, H, dv), 3)
    g = -F.softplus(_rand((B, T, H), 4)) * 0.1
    beta = torch.sigmoid(_rand((B, T, H), 5)) if rule == "delta" else None
    if rule == "delta":
        k = F.normalize(k, dim=-1)
    return q, k, v, g, beta


@pytest.mark.parametrize("rule", ["add", "delta"])
@pytest.mark.parametrize("bht", [(2, 4, 512), (1, 1, 2048)])
def test_linear_attention_forward_and_vjp(rule, bht):
    """linear_attention on the CPU (linattn/chunked.py through runtime._index_linear_attention) and
    its cotangents (runtime._index_linear_attention_vjp, autograd through the chunked form)."""
    from truestar.compiler import runtime as R
    q, k, v, g, beta = _linattn_inputs(rule, *bht)
    do = _rand(v.shape, 6)
    a = {"rule": rule, "scale": 0.5}

    def run():
        out = R._index_linear_attention(None, a, [q, k, v, g, beta])
        for i in range(3):
            out += R._index_linear_attention_vjp(None, dict(a, wrt=i), [q, k, v, g, beta, do])
        return out
    _same_bits(_at_threads(run), f"linear_attention {rule}")


@pytest.mark.parametrize("bhs", [(2, 8, 512), (1, 1, 4096)])
def test_mla_attention(bhs):
    """mla_attention on the CPU (mla/latent.composite through runtime._index_mla_attention)."""
    from truestar.compiler import runtime as R
    (B, H, S), (T, dn, r, dr, dv) = bhs, (64, 64, 128, 32, 64)
    args = [_rand((B, H, T, dn), 1), _rand((B, H, T, dr), 2), _rand((B, S, r), 3), _rand((B, S, dr), 4),
            _rand((B, T, r), 5), _rand((B, T, dr), 6), torch.full((T,), S - T, dtype=torch.int64),
            _rand((H, dn, r), 7, scale=0.1), _rand((H, dv, r), 8, scale=0.1)]
    _same_bits(_at_threads(lambda: R._index_mla_attention(None, {"scale": 0.1}, args)), "mla_attention")


@pytest.mark.parametrize("spec", ["int8", "int4:g32"])
@pytest.mark.parametrize("mk", [(512, 1024), (8, 8192)])
def test_quant_linear(spec, mk):
    """quant_linear on the CPU (quant/native.run: the float64 product rounded once to x's dtype)."""
    from truestar.quant import formats as QF
    from truestar.quant import native as QN
    x = _rand(mk, 1)
    qw = QF.quantize_weight(_rand((1024, mk[1]), 2), spec)
    bias = _rand((1024,), 3)
    _same_bits(_at_threads(lambda: QN.run(x, qw, bias, verify=False)), f"quant_linear {spec}")
