"""One read of a boolean attention mask for the forward and the backward, and no float copy of it.

The kernel IR takes a boolean mask leaf as its bytes (buffer dtype "uint8", compiler/lower.py
Lowering.bool_bytes, BOOL_BYTES; kernels read the bytes as aligned 32 bit words) and integer inputs (int32). When the program also
has the attention's backward, one library step scans the mask
(compiler/runtime.py MaskScanStep, attention_bwd.mask_scan): the forward kernel reads the row
ranges (int32 buffers) instead of computing them as reductions over the mask, and the backward
takes all eight range arrays instead of scanning the mask again (``attention_grad(ranges=)``).
Every output keeps the bits of the path before (``MASK_SCAN`` and ``BOOL_BYTES`` False).
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
import torch.nn.functional as F
from torch import nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar.compiler import attention_bwd as AB  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.compiler import lower as L  # noqa: E402
from truestar.kernel import compiler as KC  # noqa: E402
from truestar.kernel import ir as K  # noqa: E402

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous()
    if t.dtype.is_floating_point:
        t = t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])
    return t.cpu().numpy().tobytes()


# ---------------------------------------------------------------- CPU: the IR and the helpers


def test_kernel_buffers_take_bool_bytes_and_int32_inputs_but_not_outputs():
    m = K.Buffer("m", (4, 4), "uint8")
    r = K.Buffer("r", (4,), "int32")
    x = K.Buffer("x", (4, 4), "bfloat16")
    i, j = K.axis("i", 4), K.axis("j", 4)
    live = K.ne(m[i, j], 0.0) & (K.index(j) < r[i])
    # an output's default dtype is its first float load's, not the mask's or the ranges'
    o = K.output("o", (i, j), K.where(live, x[i, j], 0.0))
    assert o.dtype == "bfloat16"
    with pytest.raises(K.IRError):
        K.output("bad", (i, j), K.where(live, x[i, j], 0.0), "uint8")


def test_mask_bytes_are_read_as_aligned_32_bit_words():
    # an 8 bit load behind a dot's operands made Triton pack the attention dots' operands 4 wide (kWidth
    # 4, not 2) and moved a few outputs by one unit in the last place: the bytes come from int32 words
    from truestar.compiler import runtime as R
    from truestar.kernel import triton_backend as TB
    m = K.Buffer("m", (64, 64), "uint8")
    x = K.Buffer("x", (64, 64), "bfloat16")
    i, j = K.axis("i", 64), K.axis("j", 64)
    k = K.kernel("sel", [K.output("o", (i, j), K.where(K.ne(m[i, j], 0.0), x[i, j], 0.0), "bfloat16")])
    src, _ = TB.generate(K.canonicalize(k)[0], {})
    assert ".to(tl.pointer_type(tl.int32))" in src and "& 255" in src
    # the adapter hands the kernels a 4 byte aligned view (a copy only for a misaligned slice)
    whole = torch.zeros(65, dtype=torch.bool)
    whole[1::3] = True
    env = [whole[1:], None]
    R.AdapterStep("a", 0, 1, torch.uint8, "cpu").run(env, None)
    assert env[1].dtype is torch.uint8 and env[1].data_ptr() % 4 == 0
    assert torch.equal(env[1].bool(), whole[1:])


def test_a_mask_read_as_bytes_keeps_the_scores_dot_in_its_16_bit_dtype():
    # the mask's uint8 load (or a range array's int32 load) only selects scores: the dot keeps the
    # dtype of its float loads, as with the float copy of the mask (else a float32 dot, other bits)
    from truestar.kernel import triton_backend as TB
    from truestar.kernel import triton_conv as TC
    from truestar.kernel import verify as V
    m = K.Buffer("m", (4, 4), "uint8")
    r = K.Buffer("r", (4,), "int32")
    q = K.Buffer("q", (4, 4), "bfloat16")
    i, j = K.axis("i", 4), K.axis("j", 4)
    s = K.where(K.ne(m[i, j], 0.0) & (K.index(j) < r[i]), q[i, j], 0.0)
    for f in (TB._dot_dtype, TC._dot_dtype):
        assert f(s) == "bfloat16"
        assert f(q[i, j] * K.Buffer("x", (4, 4), "float16")[i, j]) == "float32"
    ops = L._dot_rounded(K.exp(s), q[i, j])
    assert isinstance(ops[0], K.Unary) and ops[0].op in K.ROUND_OPS   # rounded to bfloat16 as before
    assert V._grid_terms(K.where(K.ne(m[i, j], 0.0), q[i, j], 0.0) * q[i, j]) == \
        V._grid_terms(K.where(K.ne(q[i, j], 0.0), q[i, j], 0.0) * q[i, j])


def test_bitwise_check_operands_draw_a_bool_mask_as_its_float_copy_did():
    """The config check's operands: a uint8 mask is drawn like a float operand and compared with 0
    (what the float copy of the mask gave: a normal draw is never 0), not taken from the call."""
    m = torch.zeros((8, 8), dtype=torch.uint8)
    got = KC.check_operands([torch.zeros(8), m])
    assert got[1].dtype == torch.uint8 and got[1].shape == m.shape
    assert bool((got[1] == 1).all())
    idx = torch.zeros(3, dtype=torch.int64)       # an index operand stays the call's
    assert KC.check_operands([idx])[0] is idx


@pytest.mark.parametrize("shape", [(6, 6), (2, 3, 6, 6), (1, 3, 6, 6), (2, 1, 6, 6)])
def test_mask_scan_gives_eight_int32_arrays_over_the_mask_rows(shape):
    m = torch.empty(shape, dtype=torch.bool, device="meta")
    got = AB.mask_scan(m, causal=False)
    assert len(got) == 8
    assert all(t.dtype == torch.int32 and tuple(t.shape) == shape[:-1] for t in got)


# ---------------------------------------------------------------- GPU: the plan and the bits


def swa_mask(T: int, w: int) -> torch.Tensor:
    i = torch.arange(T)[:, None]
    j = torch.arange(T)[None, :]
    return (j <= i) & (j > i - w)


def doc_mask(T: int, cuts) -> torch.Tensor:
    doc = torch.zeros(T, dtype=torch.long)
    for c in cuts:
        doc[c:] += 1
    return (doc[:, None] == doc[None, :]) & (torch.arange(T)[None, :] <= torch.arange(T)[:, None])


def holes_mask(T: int) -> torch.Tensor:
    m = swa_mask(T, 200)
    m[300:340, 150:340:7] = False
    m[401, 390] = False
    m[500:520, :40] = True
    m[100:130] = False                  # dead rows
    return m


MASKS = {
    "swa": lambda T: swa_mask(T, 96),
    "doc": lambda T: doc_mask(T, [T // 3, T // 3 + 70, (3 * T) // 4]),
    "holes": holes_mask,
}


class _Masked(nn.Module):
    def forward(self, q, k, v, m):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m)


def _step(shape, mshape, dtype, monkeypatch, scan: bool, nbytes: bool):
    """The forward and the gradient of q, k and v, compiled with the scan and the byte reads on or off."""
    monkeypatch.setattr(L, "MASK_SCAN", scan)
    monkeypatch.setattr(L, "BOOL_BYTES", nbytes)
    xs = [torch.randn(shape) for _ in range(3)] + [torch.ones(mshape, dtype=torch.bool)]
    prog = ir.import_module(_Masked(), tuple(xs))
    gp = ir.grad(prog, [x.name for x in prog.inputs[:3]], seed="input")
    return compile_program(gp, "cuda", dtype, graphs="off")


def _mask_of(name: str, T: int, mshape) -> torch.Tensor:
    base = MASKS[name](T)
    if len(mshape) == 2:
        return base
    # a different mask per batch row or head where the mask varies along it
    out = torch.empty(mshape, dtype=torch.bool)
    for b in range(mshape[0]):
        for h in range(mshape[1]):
            out[b, h] = base if (b + h) % 2 == 0 else MASKS["swa"](T)
    return out


@gpu
@pytest.mark.parametrize("name", sorted(MASKS))
@pytest.mark.parametrize("D", [64, 128])
def test_training_step_scans_the_mask_once_and_keeps_the_bits(name, D, monkeypatch):
    T = 640
    shape = (2, 4, T, D)
    mshape = (T, T)
    g = torch.Generator().manual_seed(11)
    m = _mask_of(name, T, mshape)
    ins = [torch.randn(shape, generator=g).to("cuda", torch.bfloat16) for _ in range(3)] + [m.cuda()]
    ins.append(torch.randn(shape, generator=g).to("cuda", torch.bfloat16))      # the seed gradient
    new = _step(shape, mshape, "bfloat16", monkeypatch, True, True)
    kinds = [type(s).__name__ for s in new.plan.steps]
    assert kinds.count("MaskScanStep") == 1, kinds
    adapters = [s for s in new.plan.steps if type(s).__name__ == "AdapterStep"]
    assert adapters and all(s.dtype is torch.uint8 for s in adapters)
    grads = [s for s in new.plan.steps if type(s).__name__ == "IndexStep" and s.node.op == "attention_grad"]
    assert len(grads) == 1 and grads[0].ranges_slots is not None and len(grads[0].ranges_slots) == 8
    a = new(ins)
    old = _step(shape, mshape, "bfloat16", monkeypatch, False, False)
    assert "MaskScanStep" not in [type(s).__name__ for s in old.plan.steps]
    b = old(ins)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert _bits(x) == _bits(y)
    again = new(ins)
    for x, y in zip(a, again):
        assert _bits(x) == _bits(y)


@gpu
@pytest.mark.parametrize("mshape", [(2, 4, 384, 384), (2, 1, 384, 384), (1, 4, 384, 384)])
def test_four_dim_masks_scan_one_slice_per_batch_row_and_head(mshape, monkeypatch):
    T, D = 384, 64
    shape = (2, 4, T, D)
    g = torch.Generator().manual_seed(12)
    m = _mask_of("doc", T, mshape)
    ins = [torch.randn(shape, generator=g).to("cuda", torch.bfloat16) for _ in range(3)] + [m.cuda()]
    ins.append(torch.randn(shape, generator=g).to("cuda", torch.bfloat16))
    new = _step(shape, mshape, "bfloat16", monkeypatch, True, True)
    assert [type(s).__name__ for s in new.plan.steps].count("MaskScanStep") == 1
    a = new(ins)
    b = _step(shape, mshape, "bfloat16", monkeypatch, False, False)(ins)
    for x, y in zip(a, b):
        assert _bits(x) == _bits(y)


@gpu
def test_forward_alone_keeps_its_own_ranges_and_reads_the_mask_as_bytes(monkeypatch):
    """No backward in the program: no scan step (its column ranges would go unread); the forward
    computes its row ranges as before, from the mask's bytes, with the bits of the float copy."""
    T, D = 640, 128
    shape = (2, 4, T, D)
    m = MASKS["swa"](T)
    g = torch.Generator().manual_seed(13)
    mc = m.cuda()
    ins = [torch.randn(shape, generator=g).to("cuda", torch.float16) for _ in range(3)] + [mc]

    def fwd(nbytes):
        monkeypatch.setattr(L, "BOOL_BYTES", nbytes)
        xs = [torch.randn(shape) for _ in range(3)] + [torch.ones(T, T, dtype=torch.bool)]
        return compile_program(ir.import_module(_Masked(), tuple(xs)), "cuda", "float16", graphs="off")

    new = fwd(True)
    assert "MaskScanStep" not in [type(s).__name__ for s in new.plan.steps]
    assert all(s.dtype is torch.uint8 for s in new.plan.steps if type(s).__name__ == "AdapterStep")
    assert _bits(new(ins)[0]) == _bits(fwd(False)(ins)[0])
    assert mc.dtype is torch.bool and torch.equal(mc.cpu(), m)      # the caller's mask is untouched


@gpu
def test_backward_with_scanned_ranges_equals_its_own_scan():
    T, D = 576, 128
    g = torch.Generator().manual_seed(14)
    dev = [torch.randn((2, 3, T, D), generator=g).to("cuda", torch.bfloat16) for _ in range(5)]
    m = holes_mask(T).cuda()
    scale = D ** -0.5
    own = AB.attention_grad(*dev, scale, False, mask=m)
    got = AB.attention_grad(*dev, scale, False, mask=m, ranges=AB.mask_scan(m, False))
    assert _bits(own) == _bits(got)
