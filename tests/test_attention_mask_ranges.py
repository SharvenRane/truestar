"""Window and document masks walk only their live key blocks (PLAN_06 M7).

Forward: a boolean attention mask gives each query row its first live key and last live key + 1
(compiler/lower.py mask_live_ranges); the fused attention kernel walks the key blocks the union of
its rows' ranges covers (kernel/triton_backend.py _dyn_bounds); at head dim 64 the blocks inside every
row's interior run skip the mask itself (_dyn_inner). The output keeps every bit of the
dense masked walk (``MASK_RANGES`` False) and its float64 error.

Backward: ``attention_grad`` takes the mask as a sixth operand (ir/attention_grad.py mask_eligible);
the masked kernels (compiler/attention_bwd.py _triton_masked) visit each block's live tiles only,
in increasing order, and are checked against float64 with the bound of the unmasked kernels' own
tests, dead rows included (gradients 0).
"""

from __future__ import annotations

import copy
import os
import tempfile

import pytest
import torch
import torch.nn.functional as F
from torch import nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.compiler import lower as L  # noqa: E402
from truestar.compiler.attention_bwd import attention_grad  # noqa: E402
from truestar.ir.attention_grad import reference_grad  # noqa: E402

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous()
    if t.dtype.is_floating_point:
        t = t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])
    return t.cpu().numpy().tobytes()


def swa_mask(T: int, w: int) -> torch.Tensor:
    """Causal sliding window of w keys: key j for row i when i - w < j <= i."""
    i = torch.arange(T)[:, None]
    j = torch.arange(T)[None, :]
    return (j <= i) & (j > i - w)


def doc_mask(T: int, cuts, causal: bool = True) -> torch.Tensor:
    """Documents [0, c0), [c0, c1), ...: a row attends its own document's keys (causal: up to itself)."""
    doc = torch.zeros(T, dtype=torch.long)
    for c in cuts:
        doc[c:] += 1
    m = doc[:, None] == doc[None, :]
    if causal:
        m &= torch.arange(T)[None, :] <= torch.arange(T)[:, None]
    return m


class _Masked(nn.Module):
    def forward(self, q, k, v, m):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m)


def _compiled(shape, dtype: str, monkeypatch, ranges: bool):
    monkeypatch.setattr(L, "MASK_RANGES", ranges)
    # the plan path: a program image another test process recorded (shared compile cache) would answer
    # the first call without planning the kernels these tests watch (compiler/image.py)
    monkeypatch.setenv("TRUESTAR_IMAGES", "0")
    xs = [torch.randn(shape) for _ in range(3)] + [torch.ones(shape[-2], shape[-2], dtype=torch.bool)]
    prog = ir.import_module(_Masked(), tuple(xs))
    return compile_program(prog, "cuda", dtype, graphs="off")


def _rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


MASKS = {
    "swa": lambda T: swa_mask(T, 96),
    "doc": lambda T: doc_mask(T, [T // 3, T // 3 + 70, (3 * T) // 4]),
    "doc_full": lambda T: doc_mask(T, [T // 2, T // 2 + 33], causal=False),
}


@gpu
@pytest.mark.parametrize("name", sorted(MASKS))
@pytest.mark.parametrize("dtype,D", [("bfloat16", 64), ("float16", 128), ("bfloat16", 128), ("float32", 64)])
def test_forward_skips_dead_blocks_with_the_dense_bits(name, dtype, D, monkeypatch):
    T = 640
    shape = (2, 4, T, D)
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(shape, generator=g, dtype=torch.float64) for _ in range(3))
    m = MASKS[name](T)
    tdt = getattr(torch, dtype)
    ins = [t.to("cuda", tdt) for t in (q, k, v)] + [m.cuda()]
    skip = _compiled(shape, dtype, monkeypatch, True)
    dense = _compiled(shape, dtype, monkeypatch, False)
    a = skip(ins)[0]
    b = dense(ins)[0]
    assert _bits(a) == _bits(b)
    want = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    torch_err = _rel(F.scaled_dot_product_attention(*ins[:3], attn_mask=ins[3]).cpu(), want)
    assert _rel(a.cpu(), want) <= 2 * torch_err + 1e-6


@gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_forward_dead_rows_are_zero_and_keep_the_dense_bits(dtype, monkeypatch):
    T, D = 320, 64
    shape = (1, 2, T, D)
    m = swa_mask(T, 40)
    m[100:170] = False            # rows with no live key: zeros (torch's rule)
    g = torch.Generator().manual_seed(4)
    tdt = getattr(torch, dtype)
    ins = [torch.randn(shape, generator=g).to("cuda", tdt) for _ in range(3)] + [m.cuda()]
    a = _compiled(shape, dtype, monkeypatch, True)(ins)[0]
    b = _compiled(shape, dtype, monkeypatch, False)(ins)[0]
    assert _bits(a) == _bits(b)
    assert not a[:, :, 100:170].any() and torch.isfinite(a).all()


def holes_mask(T: int) -> torch.Tensor:
    """A window mask with holes in some rows (their live keys are not one run), whole runs elsewhere,
    and rows of both kinds inside one block of query rows."""
    m = swa_mask(T, 200)
    m[300:340, 150:340:7] = False
    m[401, 390] = False
    m[500:520, :40] = True              # a row with two runs
    return m


@gpu
@pytest.mark.parametrize("name", sorted(MASKS) + ["holes"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_forward_interior_runs_keep_the_dense_bits(name, dtype, monkeypatch):
    """Head dim 64 takes the rows' interior runs (lower.MASK_RUNS_MAX_HEAD): the key blocks inside
    every row's run skip the mask (triton_backend._dyn_inner). The kernel must plan them, and the
    output keeps the bits of the walk without runs and of the dense walk."""
    from truestar.kernel import triton_backend as TB
    T, D = 640, 64
    shape = (2, 4, T, D)
    g = torch.Generator().manual_seed(3)
    m = holes_mask(T) if name == "holes" else MASKS[name](T)
    tdt = getattr(torch, dtype)
    ins = [torch.randn(shape, generator=g).to("cuda", tdt) for _ in range(3)] + [m.cuda()]
    seen = []
    orig = TB._dyn_inner

    def spy(p):
        r = orig(p)
        seen.append(bool(r[0]) and bool(r[1]))
        return r
    monkeypatch.setattr(TB, "_dyn_inner", spy)
    runs = _compiled(shape, dtype, monkeypatch, True)(ins)[0]
    assert any(seen)
    monkeypatch.setattr(L, "MASK_RUNS_MAX_HEAD", 0)
    seen.clear()
    plain = _compiled(shape, dtype, monkeypatch, True)(ins)[0]
    assert not any(seen)
    dense = _compiled(shape, dtype, monkeypatch, False)(ins)[0]
    assert _bits(runs) == _bits(plain) == _bits(dense)


@gpu
@pytest.mark.parametrize("name", sorted(MASKS) + ["holes"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_forward_whole_run_programs_keep_the_dense_bits(name, dtype, monkeypatch):
    """Rows whose live keys are one whole run go to a second launch of the kernel whose scores never
    read the mask (triton_backend.WHOLE_RUNS, RUNS 2); the others stay in the first (RUNS 1), and
    "holes" puts rows of both kinds in one program. Both launches must be planned, and the output keeps
    the bits of the one launch walk and of the dense walk."""
    from truestar.kernel import triton_backend as TB
    T, D = 640, 64
    shape = (2, 4, T, D)
    g = torch.Generator().manual_seed(5)
    m = holes_mask(T) if name == "holes" else MASKS[name](T)
    tdt = getattr(torch, dtype)
    ins = [torch.randn(shape, generator=g).to("cuda", tdt) for _ in range(3)] + [m.cuda()]
    seen = []
    orig = TB.whole_runs

    def spy(p, cfg):
        r = orig(p, cfg)
        seen.append(r)
        return r
    monkeypatch.setattr(TB, "whole_runs", spy)
    two = _compiled(shape, dtype, monkeypatch, True)(ins)[0]
    assert any(seen)
    monkeypatch.setattr(TB, "WHOLE_RUNS", False)
    seen.clear()
    one = _compiled(shape, dtype, monkeypatch, True)(ins)[0]
    assert not any(seen)
    dense = _compiled(shape, dtype, monkeypatch, False)(ins)[0]
    assert _bits(two) == _bits(one) == _bits(dense)


@gpu
@pytest.mark.parametrize("name", sorted(MASKS))
@pytest.mark.parametrize("dtype,D", [(torch.bfloat16, 64), (torch.float16, 128), (torch.bfloat16, 128)])
def test_masked_backward_against_float64_and_bitwise_repeatable(name, dtype, D):
    T = 576
    g = torch.Generator().manual_seed(7)
    q, k, v, do = (torch.randn((2, 3, T, D), generator=g, dtype=torch.float64) for _ in range(4))
    m = MASKS[name](T)
    m[200:230] = False                      # dead rows too
    scale = D ** -0.5
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=scale)
    o = torch.where(m.any(-1)[:, None], o, torch.zeros((), dtype=o.dtype))
    dev = [t.to("cuda", dtype) for t in (q, k, v, o, do)]
    got = attention_grad(*dev, scale, False, mask=m.cuda())
    again = attention_grad(*dev, scale, False, mask=m.cuda())
    assert _bits(got) == _bits(again)
    want = reference_grad(q, k, v, do, scale, False, mask=m)
    # the bound: torch's own 16 bit autograd through the masked attention, against the same float64
    leaves = [t.to("cuda", dtype).requires_grad_() for t in (q, k, v)]
    ot = F.scaled_dot_product_attention(*leaves, attn_mask=m.cuda(), scale=scale)
    tg = torch.autograd.grad(ot, leaves, do.to("cuda", dtype))
    assert not got[0][:, :, 200:230].any()       # a dead row's dq
    for a, t, w in zip(got, tg, want):
        assert torch.isfinite(a).all()
        assert _rel(a.cpu(), w) <= 2 * _rel(torch.nan_to_num(t).cpu(), w) + 1e-6


@pytest.mark.parametrize("dead", [False, True])
def test_masked_attention_grad_is_one_op_and_equals_autograd_in_float64(dead, monkeypatch):
    """One attention_grad for a masked attention; its float64 gradients equal torch.autograd's
    through float64 SDPA (dead rows: zeros, as torch) and, without dead rows, the lowering's.
    With a dead row the lowering gives NaN in dv (0 * the NaN softmax of an all masked row), so it
    is not the reference there."""
    T = 9
    m = swa_mask(T, 3)
    if dead:
        m[4] = False

    class M(nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m)

    xs = [torch.randn((2, 2, T, 4), dtype=torch.float64) for _ in range(3)]
    prog = ir.import_module(M(), tuple(xs))
    g = ir.grad(prog, [v.name for v in prog.inputs], seed="ones")
    assert g.op_counts().get("attention_grad") == 1
    got = ir.run(g, *xs)
    leaves = [t.clone().requires_grad_() for t in xs]
    o = F.scaled_dot_product_attention(*leaves, attn_mask=m)
    want = [o.detach()] + list(torch.autograd.grad(o, leaves, torch.ones_like(o)))
    for a, b in zip(got, want):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-13)
    if not dead:
        monkeypatch.setattr("truestar.ir.attention_grad.ENABLED", False)
        g0 = ir.grad(ir.import_module(M(), tuple(xs)), [v.name for v in prog.inputs], seed="ones")
        assert "attention_grad" not in g0.op_counts()
        for a, b in zip(got, ir.run(g0, *xs)):
            assert torch.allclose(a, b, rtol=1e-12, atol=1e-13)


class _TwoLayers(nn.Module):
    """Two attentions in a row, as in every layer stack: the second reads the first's output. Each
    boolean mask is made in the program from a float input (b > 0), as a model's mask is made from
    its attention mask: one mask read by both layers, or one mask each."""

    def __init__(self, shared: bool):
        super().__init__()
        self.shared = shared

    def forward(self, q, k, v, b1, b2):
        m1 = b1 > 0
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=m1)
        return F.scaled_dot_product_attention(h, k, v, attn_mask=m1 if self.shared else b2 > 0)


@gpu
@pytest.mark.parametrize("shared", [True, False], ids=["one_mask", "two_masks"])
def test_two_layers_compile_and_keep_the_dense_bits(shared, monkeypatch):
    """Every layer's attention kernel reads its own range values and no operand of a later layer.
    Before the fix the range reductions of one mask in two layers became one kernel
    (Lowering._reduction_pairs), and the first layer's attention kernel was given the second
    attention node and read its q, k and v before they were written: IRError at build."""
    T, D = 320, 64
    shape = (1, 2, T, D)
    m1, m2 = swa_mask(T, 40), doc_mask(T, [100, 230])
    b1, b2 = (torch.where(m, 1.0, -1.0) for m in (m1, m2))
    g = torch.Generator().manual_seed(6)
    q, k, v = (torch.randn(shape, generator=g, dtype=torch.float64) for _ in range(3))
    ins = [t.to("cuda", torch.bfloat16) for t in (q, k, v)] + [b1.cuda(), b2.cuda()]

    def compiled(ranges):
        monkeypatch.setattr(L, "MASK_RANGES", ranges)
        xs = [torch.randn(shape) for _ in range(3)] + [torch.randn(T, T) for _ in range(2)]
        return compile_program(ir.import_module(_TwoLayers(shared), tuple(xs)), "cuda", "bfloat16", graphs="off")

    skip = compiled(True)
    kinds = [k["shape"] for k in skip.report.kernels]
    assert kinds.count("attention") == 2, kinds
    a = skip(ins)[0]
    assert _bits(a) == _bits(compiled(False)(ins)[0])
    want = _TwoLayers(shared)(q, k, v, b1.double(), b2.double())
    assert _rel(a.cpu(), want) <= 2 * _rel(_TwoLayers(shared)(*ins[:3], b1.cuda(), b2.cuda()).cpu(), want) + 1e-6


@gpu
def test_two_layer_model_kernels_hold_one_attention_each():
    """testing_hf's GPT-2 (two layers, one boolean mask read by both, symbolic batch) builds on CUDA,
    and each attention kernel holds one attention node. Before the fix, _row_bundles joined layer 2's
    range reductions into layer 1's kernel and the head of that kernel carried all of its nodes to
    its readers' region check, so layer 1's attention kernel held both attention nodes and read
    layer 2's q, k and v before they were written (IRError at build)."""
    from truestar import testing_hf
    model, args = testing_hf.build("gpt2", batch=3, seed=4)
    B = torch.export.Dim("B", min=1, max=64)
    a64 = tuple(a.double() if a.is_floating_point() else a for a in args)
    prog = ir.import_module(copy.deepcopy(model).double(), a64, dynamic_shapes=({0: B},))
    cp = compile_program(prog, "cuda", "float32")
    att = [s for s in cp.plan.steps if s.kind == "kernel" and any(n.op == "attention" for n in getattr(s, "nodes", ()))
           and type(s).__name__ == "KernelStep" and s.ck.plan_kind == "attention"]
    assert len(att) == 2 and all([n.op for n in s.nodes].count("attention") == 1 for s in att), \
        [[n.op for n in s.nodes] for s in att]
    _, xs = testing_hf.build("gpt2", batch=3, seed=5)
    outs = cp(list(xs))             # verified against ir.run on the first call (raises otherwise)
    want = ir.run(prog, *[x.double() if x.is_floating_point() else x for x in xs])
    want = want if isinstance(want, (list, tuple)) else [want]
    got = outs[0].cpu().double()
    assert ((got - want[0]).abs().max() / want[0].abs().max()).item() < 1e-3
