"""Conformance tests for the contraction and pooling rules of docs/SEMANTICS.md (SEM-MATMUL-*,
SEM-LINEAR-*, SEM-QUANT_LINEAR-*, SEM-ATTENTION-*, SEM-CONV2D-*, SEM-CONV_TRANSPOSE2D-*,
SEM-MAX_POOL2D-*, SEM-AVG_POOL2D-*, SEM-ADAPTIVE_AVG_POOL2D-*, SEM-ADAPTIVE_MAX_POOL2D-*).

Compiled CPU programs are few and batched: each one carries the planted cases of several rules
(order of the sum, bias placement, special values) next to seeded data, and its output is checked
bit for bit against an emulation of the documented rule, then recorded as a golden.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import semharness as sh
import truestar
from truestar import Tensor, ops
from truestar.compiler import CompiledExecutor
from truestar.frontend.errors import FrontendError, FrontendShapeError, UnsupportedConstructError
from truestar.kernel.ordersum import order_free_sum_numpy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cpu_acc_ref as R  # noqa: E402  (tests/cpu_acc_ref.py: the CPU contraction contracts, exact)

P60 = 2.0 ** 60
QNAN = 0x7FC00000
T24 = 2.0 ** -24


@pytest.fixture(params=["float32", "float64"])
def contract(request, monkeypatch):
    """The CPU contraction contract of the compiled executor (kernel/cpu_backend.acc_mode): the
    float32 default of 0.3.1, and TRUESTAR_CPU_ACC=float64, the 0.3.0 contract, whose goldens keep
    their 0.3.0 digests under the case id with "@float64" appended."""
    if request.param == "float64":
        monkeypatch.setenv("TRUESTAR_CPU_ACC", "float64")
    else:
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    return request.param


def gid(case_id, contract):
    """The golden case id of ``case_id`` under ``contract``."""
    return case_id if contract == "float32" else case_id + "@float64"


def f32_bits(t):
    return t.detach().contiguous().view(torch.int32)


def same_bits(a, b):
    return torch.equal(f32_bits(a.float()), f32_bits(b.float()))


# ----------------------------------------------------------------------------- emulations


def seq_matmul(a, b):
    """The documented CPU contraction: float64 accumulator from +0.0, exact products, k = 0, 1, ...,
    one rounding to float32 at the end."""
    a64, b64 = a.double(), b.double()
    acc = torch.zeros(torch.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (a.shape[-2], b.shape[-1]),
                      dtype=torch.float64)
    for k in range(a.shape[-1]):
        acc = acc + a64[..., :, k:k + 1] * b64[..., k:k + 1, :]
    return acc


def cpu_matmul(a, b, contract):
    """The compiled CPU matmul of float32 (or exactly widened 16 bit) operands under ``contract``,
    float32: tests/cpu_acc_ref.py (float32: one fma per product, k in order, from +0.0)."""
    if contract == "float64":
        return seq_matmul(a, b).float()
    return torch.from_numpy(R.matmul_array(a.float().numpy(), b.float().numpy()))


def flat_conv(x, w, b, stride, padding, dilation, groups):
    """The float32 contract's conv2d: one float32 accumulator over the flattened (c, u, v), one fma
    per tap (tests/cpu_acc_ref.py), then the bias added to that float32 value with one rounding."""
    s = R.conv2d(x.numpy(), w.numpy(), stride, padding, dilation, groups)
    if b is not None:
        s = R.add32(s, b.numpy()[None, :, None, None])
    return torch.from_numpy(s)


def cpu_conv(x, w, b, stride, padding, dilation, groups, contract):
    if contract == "float64":
        return nested_conv(x, w, b, stride, padding, dilation, groups).float()
    return flat_conv(x, w, b, stride, padding, dilation, groups)


def nested_conv(x, w, b, stride, padding, dilation, groups):
    """sum over c (outer) of sum over u of sum over v of x * w, each level its own float64
    accumulator from +0.0; zero padded taps; then + bias in float64; float64 result."""
    (sh_, sw), (ph, pw), (dh, dw) = stride, padding, dilation
    N, C, H, W = x.shape
    O, Cg, KH, KW = w.shape
    OCg = O // groups
    xp = F.pad(x.double(), (pw, pw, ph, ph))
    OH = (H + 2 * ph - dh * (KH - 1) - 1) // sh_ + 1
    OW = (W + 2 * pw - dw * (KW - 1) - 1) // sw + 1
    out = torch.zeros(N, O, OH, OW, dtype=torch.float64)
    for o in range(O):
        g = o // OCg
        acc_c = torch.zeros(N, OH, OW, dtype=torch.float64)
        for c in range(Cg):
            acc_u = torch.zeros(N, OH, OW, dtype=torch.float64)
            for u in range(KH):
                acc_v = torch.zeros(N, OH, OW, dtype=torch.float64)
                for v in range(KW):
                    patch = xp[:, g * Cg + c, u * dh: u * dh + sh_ * (OH - 1) + 1: sh_,
                               v * dw: v * dw + sw * (OW - 1) + 1: sw]
                    acc_v = acc_v + patch * float(w[o, c, u, v])
                acc_u = acc_u + acc_v
            acc_c = acc_c + acc_u
        out[:, o] = acc_c
    if b is not None:
        out = out + b.double()[None, :, None, None]
    return out


def nested_conv_transpose(x, w, stride, padding, output_padding, dilation):
    """conv_transpose2d (groups 1) as the CPU computes it: for output (h, w) the nested float64 sum
    over input channel o (outer), u, v of x[o, (h + p - u d) / s, ...] * w[o, c, u, v], a term only
    where the division is exact and in range."""
    (s0, s1), (p0, p1), (d0, d1) = stride, padding, dilation
    N, Ci, H, W = x.shape
    _, Co, KH, KW = w.shape
    OH = (H - 1) * s0 - 2 * p0 + d0 * (KH - 1) + output_padding[0] + 1
    OW = (W - 1) * s1 - 2 * p1 + d1 * (KW - 1) + output_padding[1] + 1
    x64, w64 = x.double(), w.double()
    out = torch.zeros(N, Co, OH, OW, dtype=torch.float64)
    hh = torch.arange(OH)[:, None]
    ww = torch.arange(OW)[None, :]
    for o in range(Ci):
        acc_u = torch.zeros(N, Co, OH, OW, dtype=torch.float64)
        for u in range(KH):
            acc_v = torch.zeros(N, Co, OH, OW, dtype=torch.float64)
            for v in range(KW):
                nh, nw = hh + p0 - u * d0, ww + p1 - v * d1
                ok = (nh % s0 == 0) & (nw % s1 == 0) & (nh >= 0) & (nw >= 0) & (nh // s0 < H) & (nw // s1 < W)
                ih = torch.where(ok, nh // s0, 0).expand(OH, OW)
                iw = torch.where(ok, nw // s1, 0).expand(OH, OW)
                g = x64[:, o][:, ih, iw]                      # [N, OH, OW]
                term = torch.where(ok, g, torch.zeros_like(g))[:, None] * w64[o, :, u, v][None, :, None, None]
                acc_v = acc_v + term
            acc_u = acc_u + acc_v
        out = out + acc_u
    return out


def flat_conv_transpose32(x, w, stride, padding, output_padding, dilation):
    """conv_transpose2d (groups 1) under the float32 contract: for output (h, w) one float32
    accumulator from +0.0 over input channel o (outer), u, v, one fma of x[o, (h + p - u d) / s, ...]
    and w[o, c, u, v] per term where the divisions are exact and in range; float32 result."""
    (s0, s1), (p0, p1), (d0, d1) = stride, padding, dilation
    N, Ci, H, W = x.shape
    _, Co, KH, KW = w.shape
    OH = (H - 1) * s0 - 2 * p0 + d0 * (KH - 1) + output_padding[0] + 1
    OW = (W - 1) * s1 - 2 * p1 + d1 * (KW - 1) + output_padding[1] + 1
    xn, wn = x.numpy(), w.numpy()
    acc = np.zeros((N, Co, OH, OW), np.float32)
    hh = np.arange(OH)[:, None]
    ww = np.arange(OW)[None, :]
    for o in range(Ci):
        for u in range(KH):
            for v in range(KW):
                nh, nw = hh + p0 - u * d0, ww + p1 - v * d1
                ok = (nh % s0 == 0) & (nw % s1 == 0) & (nh >= 0) & (nw >= 0) & (nh // s0 < H) & (nw // s1 < W)
                ih = np.broadcast_to(np.where(ok, nh // s0, 0), (OH, OW))
                iw = np.broadcast_to(np.where(ok, nw // s1, 0), (OH, OW))
                g = xn[:, o][:, ih, iw][:, None]                    # [N, 1, OH, OW]
                step = R.fma32_array(g, wn[o, :, u, v][None, :, None, None], acc)
                acc = np.where(np.broadcast_to(ok, acc.shape), step, acc)
    return torch.from_numpy(acc)


def adaptive_windows(n, o):
    return [((i * n) // o, -(-((i + 1) * n) // o)) for i in range(o)]


def two_pass_avg(x, oh, ow):
    """The documented compiled adaptive average: columns first, each window an order free sum
    (docs/ORDER_FREE_SUM.md) rounded to float32, divided by its count in float64 and rounded to
    float32; then the rows of that result the same way."""
    xn = x.numpy()

    def osum(a, axis):
        return order_free_sum_numpy(a, axis=axis).astype(np.float64)

    cols = np.stack([(osum(xn[..., a:b], -1) / (b - a)).astype(np.float32)
                     for a, b in adaptive_windows(xn.shape[-1], ow)], axis=-1)
    rows = np.stack([(osum(cols[..., a:b, :], -2) / (b - a)).astype(np.float32)
                     for a, b in adaptive_windows(xn.shape[-2], oh)], axis=-2)
    return torch.from_numpy(np.ascontiguousarray(rows))


# ----------------------------------------------------------------------------- functions


def mm(a, b):
    return a @ b


def mm_ops(a, b):
    return ops.matmul(a, b)


def mm_torch(a, b):
    return torch.matmul(a, b)


def mm_scalar(a):
    return a @ 2.0


def lin(x, w, b):
    return ops.linear(x, w, b)


def lin_nobias(x, w):
    return ops.linear(x, w)


def lin_torch(x, w, b):
    return F.linear(x, w, b)


def qlin(x, d, s, spec):
    return ops.quant_linear(x, d, s, spec=spec)


def qlin_zero(x, d, s, z, b, spec):
    return ops.quant_linear(x, d, s, zero=z, bias=b, spec=spec)


def qlin_perm(x, d, s, p, spec):
    return ops.quant_linear(x, d, s, perm=p, spec=spec)


def att(q, k, v):
    return ops.attention(q, k, v)


def att_mask(q, k, v, m):
    return ops.attention(q, k, v, mask=m)


def att_causal(q, k, v):
    return ops.attention(q, k, v, is_causal=True)


def att_gqa_window(q, k, v):
    return ops.attention(q, k, v, is_causal=True, window=3, enable_gqa=True, scale=0.3)


def att_window_mask(q, k, v, m):
    return ops.attention(q, k, v, mask=m, is_causal=True, window=2)


def att_gqa(q, k, v):
    return ops.attention(q, k, v, enable_gqa=True)


def att_window_nocausal(q, k, v):
    return ops.attention(q, k, v, window=2)


def att_window_zero(q, k, v):
    return ops.attention(q, k, v, is_causal=True, window=0)


def att_sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def att_dropout(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)


def att_scale(q, k, v, s):
    return ops.attention(q, k, v, scale=s)


def conv_pad(x, w, b):
    return ops.conv2d(x, w, b, padding=1)


def conv_geo(x, w):
    return ops.conv2d(x, w, stride=(2, 1), padding=(1, 0), dilation=(1, 2), groups=2)


def conv_attrs(x, w, stride, padding, dilation, groups):
    return ops.conv2d(x, w, stride=stride, padding=padding, dilation=dilation, groups=groups)


def conv_bias(x, w, b):
    return ops.conv2d(x, w, b)


def convt(x, w, b):
    return ops.conv_transpose2d(x, w, b, stride=2, padding=1, output_padding=1)


def convt_attrs(x, w, stride, padding, output_padding, groups, dilation):
    return ops.conv_transpose2d(x, w, stride=stride, padding=padding, output_padding=output_padding,
                                groups=groups, dilation=dilation)


def maxpool(x):
    return ops.max_pool2d(x, 3, stride=2, padding=1)


def maxpool_attrs(x, k, s, p):
    return ops.max_pool2d(x, k, stride=s, padding=p)


def avgpool(x):
    return ops.avg_pool2d(x, 3)


def avgpool_k(x, k):
    return ops.avg_pool2d(x, k)


def aavg(x):
    return ops.adaptive_avg_pool2d(x, (3, 4))


def aavg_size(x, size):
    return ops.adaptive_avg_pool2d(x, size)


def amax_pool(x):
    return ops.adaptive_max_pool2d(x, (2, 3))


def amax_size(x, size):
    return ops.adaptive_max_pool2d(x, size)


def z(*shape, dtype=torch.float32):
    return torch.zeros(*shape, dtype=dtype)


def ref_raises(fn, *inputs, cls=FrontendError, code=None):
    with pytest.raises(cls) as ei:
        sh.run(fn, *inputs)
    if code is not None:
        assert ei.value.code == code, (ei.value.code, str(ei.value))
    return ei.value


# ============================================================================= matmul


@pytest.mark.semantics("SEM-MATMUL-1")
def test_matmul_spellings_and_rank():
    a, b = sh.seeded(2, 3, seed=1), sh.seeded(3, 4, seed=2)
    want = sh.run(mm, a, b)
    assert torch.equal(sh.run(mm_ops, a, b), want) and torch.equal(sh.run(mm_torch, a, b), want)
    for x, y in ((z(3), z(3, 2)), (z(2, 3), z(3))):
        e = ref_raises(mm, x, y, cls=FrontendShapeError, code="shape_mismatch")
        assert "rank 2 or more" in str(e)
    ref_raises(mm_ops, z(3), z(3, 2), cls=FrontendShapeError, code="shape_mismatch")
    ref_raises(mm_scalar, z(2, 2), code="type_error")


@pytest.mark.semantics("SEM-MATMUL-2")
def test_matmul_shapes_dtypes_and_broadcast():
    ref_raises(mm, z(2, 3), z(3, 2, dtype=torch.float64), cls=FrontendShapeError, code="dtype_mismatch")
    ref_raises(mm, z(2, 3), z(4, 2), cls=FrontendShapeError, code="shape_mismatch")
    ref_raises(mm, z(2, 2, 3), z(3, 3, 2), cls=FrontendShapeError, code="shape_mismatch")
    a, b = sh.seeded(2, 1, 4, 3, seed=3), sh.seeded(5, 3, 6, seed=4)
    r = sh.run(mm, a, b)
    assert r.shape == (2, 5, 4, 6)
    assert torch.allclose(r, a.double() @ b.double(), rtol=0, atol=1e-12)
    ai = torch.arange(6, dtype=torch.int64).reshape(2, 3)
    bi = torch.arange(6, dtype=torch.int64).reshape(3, 2)
    for ex in ("ref", "cpu"):
        ri = sh.run(mm, ai, bi, executor=ex)
        assert ri.dtype == torch.int64 and torch.equal(ri, ai @ bi)


@pytest.mark.semantics("SEM-MATMUL-3")
def test_matmul_reference_is_float64_product():
    a, b = sh.seeded(5, 7, seed=5), sh.seeded(7, 3, seed=6)
    r = sh.run(mm, a, b)
    assert r.dtype == torch.float64
    assert torch.allclose(r, a.double() @ b.double(), rtol=1e-15, atol=0)
    # the exact sum of a cancelling row: float64 keeps the 1 that float32 would lose
    x = torch.tensor([[1.0, 2.0 ** -30, -1.0]])
    assert sh.run(mm, x, torch.ones(3, 1)).item() == 2.0 ** -30


def _special_matmul_operands():
    nan_a = sh.f32_bits(0x7FC00001)
    rows = [
        [P60, -P60, 1.0, 0.0],               # sequential: 1
        [1.0, P60, -P60, 0.0],               # sequential: 0 (exact sum 1)
        [P60, 1.0, -P60, 1.0],               # sequential: 1 (exact sum 2)
        [1.0, 2.0 ** -24, 2.0 ** -24, 0.0],  # float32: 1 (two ties to even); float64 contract: 1 + 2^-23
        [-0.0, -0.0, -0.0, -0.0],            # all products -0: +0
        [nan_a, 1.0, 1.0, 1.0],              # NaN: canonical quiet NaN
        [math.inf, 1.0, 0.0, 0.0],           # inf, inf * 0, -inf
        [sh.SPECIALS_F32["max"], sh.SPECIALS_F32["max"], -sh.SPECIALS_F32["max"], 0.0],  # float32: inf; float64: max
        [sh.SPECIALS_F32["min_sub"], sh.SPECIALS_F32["min_sub"], 0.0, 0.0],  # subnormal result exact
    ]
    a = torch.tensor(rows, dtype=torch.float32)
    a[5, 0] = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)[0]
    b = torch.tensor([[1.0, 0.0, -1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    return a, b


@pytest.mark.semantics("SEM-MATMUL-4", "SEM-MATMUL-6", "SEM-MATMUL-7")
def test_matmul_cpu_sequential_order_accumulator_and_specials(contract):
    a, b = _special_matmul_operands()
    c = sh.run(mm, a, b, executor="cpu")
    want = cpu_matmul(a, b, contract)
    nan = torch.isnan(want)
    assert torch.equal(torch.isnan(c), nan)
    assert torch.equal(f32_bits(c)[~nan], f32_bits(want)[~nan])
    assert all(v == QNAN for v in f32_bits(c)[nan].tolist())
    col0 = c[:, 0].tolist()
    assert col0[0] == 1.0 and col0[1] == 0.0 and col0[2] == 1.0       # the order is k = 0, 1, 2, ...
    # another order of the same float32 terms gives other bits: k reversed (row 1 gives 1) and
    # pairwise (a0 + a1) + (a2 + a3) (row 2 gives 0)
    rev = cpu_matmul(a.flip(-1), b.flip(0), contract)[:, 0].tolist()
    assert rev[1] == 1.0
    pair = cpu_matmul(a[:, :2], b[:2], contract) + cpu_matmul(a[:, 2:], b[2:], contract)
    assert pair[2, 0].item() == 0.0
    assert f32_bits(c[4]).tolist() == [0, 0, 0]                           # +0, never -0
    assert c[6].tolist()[0] == math.inf and math.isnan(c[6, 1]) and c[6, 2] == -math.inf
    big = sh.SPECIALS_F32["max"]
    if contract == "float32":
        assert col0[3] == 1.0                         # float32 accumulator: 1 + 2^-24 is a tie, to even, twice
        assert c[7].tolist() == [math.inf, 0.0, -big]   # max + max overflows the float32 partial sum
    else:
        assert col0[3] == 1.0 + 2.0 ** -23            # float64 accumulator
        assert c[7].tolist() == [big, 0.0, -big]      # max + max - max: the float64 partial 2 max is kept
    other = cpu_matmul(a, b, "float64" if contract == "float32" else "float32")
    assert not same_bits(c[3:4], other[3:4]) and not same_bits(c[7:8], other[7:8])
    assert f32_bits(c[8, :1]).tolist() == [2]
    sh.golden(gid("matmul/specials", contract), c)


@pytest.mark.semantics("SEM-MATMUL-7")
def test_matmul_cpu_overflow_is_the_correctly_rounded_infinity(contract):
    big = sh.SPECIALS_F32["max"]
    a = torch.tensor([[big, big], [1.0, 2.0]])
    assert sh.run(mm, a, torch.ones(2, 1), executor="cpu").tolist() == [[math.inf], [3.0]]


@pytest.mark.semantics("SEM-MATMUL-4", "SEM-MATMUL-5")
def test_matmul_cpu_rows_independent_of_m_and_tiles(contract):
    K, N = 300, 130                       # N crosses the 128 column tile of the vector form
    a, b = sh.seeded(37, K, seed=7), sh.seeded(K, N, seed=8)
    want = cpu_matmul(a, b, contract)
    full = sh.run(mm, a, b, executor="cpu")
    assert same_bits(full, want)
    assert not same_bits(full, cpu_matmul(a, b, "float64" if contract == "float32" else "float32"))
    for m in (1, 5):
        part = sh.run(mm, a[:m].contiguous(), b, executor="cpu")
        assert same_bits(part, full[:m])
    sh.golden(gid("matmul/m37_k300_n130", contract), full)


@pytest.mark.semantics("SEM-MATMUL-2", "SEM-MATMUL-5")
def test_matmul_cpu_batch_broadcast(contract):
    a, b = sh.seeded(2, 1, 4, 3, seed=3), sh.seeded(5, 3, 6, seed=4)
    c = sh.run(mm, a, b, executor="cpu")
    assert c.shape == (2, 5, 4, 6)
    assert same_bits(c, cpu_matmul(a, b, contract))
    for i in range(2):
        for j in range(5):
            assert same_bits(c[i, j], cpu_matmul(a[i, 0], b[j], contract))
    sh.golden(gid("matmul/broadcast", contract), c)


@pytest.mark.semantics("SEM-MATMUL-8")
def test_matmul_empty_inner_dim_is_zero():
    a, b = z(3, 0), z(0, 2)
    r = sh.run(mm, a, b)
    assert r.shape == (3, 2) and f32_bits(r.float()).tolist() == [[0, 0]] * 3
    c = sh.run(mm, a, b, executor="cpu")
    assert c.shape == (3, 2) and f32_bits(c).tolist() == [[0, 0]] * 3


@pytest.mark.semantics("SEM-MATMUL-6")
@pytest.mark.parametrize("ex,dt,small,up", [("cpu16", torch.float16, 2.0 ** -11, 2.0 ** -10),
                                            ("cpubf16", torch.bfloat16, 2.0 ** -8, 2.0 ** -7)])
def test_matmul_16bit_rounds_through_float32(ex, dt, small, up, contract):
    # exact sum 1 + half an ulp + 2^-30: the correctly rounded 16 bit value is 1 + ulp, but the
    # float32 rounding drops 2^-30 first and the 16 bit rounding of the tie goes to even, 1
    a = torch.tensor([[1.0, small, 2.0 ** -15]]).to(dt)
    b = torch.tensor([[1.0], [1.0], [2.0 ** -15]]).to(dt)
    exact = a.double() @ b.double()
    assert exact.item() == 1.0 + small + 2.0 ** -30     # above the tie: correctly rounded is 1 + up
    assert 1.0 + up - exact.item() < exact.item() - 1.0
    c = sh.run(mm, a, b, executor=ex)
    assert c.dtype == dt and c.item() == 1.0
    assert torch.equal(c, exact.float().to(dt))
    # on seeded data: the float32 sum of the contract (the float32 rounding of the float64 sum
    # under TRUESTAR_CPU_ACC=float64), then the 16 bit rounding
    x, y = sh.seeded(6, 40, seed=9).to(dt), sh.seeded(40, 5, seed=10).to(dt)
    got = sh.run(mm, x, y, executor=ex)
    assert torch.equal(got, cpu_matmul(x, y, contract).to(dt))


# ============================================================================= linear


@pytest.mark.semantics("SEM-LINEAR-1")
def test_linear_shapes_and_errors():
    x, w, b = sh.seeded(2, 3, 5, seed=11), sh.seeded(4, 5, seed=12), sh.seeded(4, seed=13)
    r = sh.run(lin, x, w, b)
    assert r.shape == (2, 3, 4) and r.dtype == torch.float64
    assert torch.equal(sh.run(lin_torch, x, w, b), r)
    ref_raises(lin_nobias, z(2, 3), z(4, 5), cls=FrontendShapeError, code="shape_mismatch")
    ref_raises(lin_nobias, z(2, 3), z(3, 4), cls=FrontendShapeError, code="shape_mismatch")
    ref_raises(lin_nobias, z(2, 3), z(3), cls=FrontendShapeError, code="shape_mismatch")
    ref_raises(lin, z(2, 3), z(4, 3), z(3), cls=FrontendShapeError, code="shape_mismatch")
    with sh.raises_code("TS023"):
        ops.linear(z(2, 3), z(4, 5))
    r1 = sh.run(lin_nobias, sh.seeded(3, seed=14), sh.seeded(4, 3, seed=15))
    assert r1.shape == (4,)


@pytest.mark.semantics("SEM-LINEAR-2")
def test_linear_operand_dtypes_must_match():
    ref_raises(lin_nobias, z(2, 3), z(4, 3, dtype=torch.float64), cls=FrontendShapeError, code="dtype_mismatch")


@pytest.mark.semantics("SEM-LINEAR-2", "SEM-LINEAR-3")
def test_linear_reference_formula():
    x, w, b = sh.seeded(2, 3, 5, seed=11), sh.seeded(4, 5, seed=12), sh.seeded(4, seed=13)
    r = sh.run(lin, x, w, b)
    assert torch.allclose(r, x.double() @ w.double().T + b.double(), rtol=1e-15, atol=1e-15)
    assert sh.run(lin, x.double(), w.double(), b.double()).dtype == torch.float64


@pytest.mark.semantics("SEM-LINEAR-4")
def test_linear_cpu_bias_after_the_sum(contract):
    x, w, b = sh.seeded(2, 3, 5, seed=16), sh.seeded(4, 5, seed=17), sh.seeded(4, seed=18)
    x[0, 0] = torch.tensor([1.0, 2.0 ** -30, 0.0, 0.0, 0.0])
    x[0, 1] = torch.tensor([P60, 1.0, -P60, 0.0, 0.0])
    w[0] = 1.0
    b[0] = -1.0
    c = sh.run(lin, x, w, b, executor="cpu")
    if contract == "float32":
        want = torch.from_numpy(R.add32(R.matmul_array(x.numpy(), w.T.numpy()), b.numpy()))
        assert same_bits(c, want)
        assert c[0, 0, 0].item() == 0.0               # 1 + 2^-30 is 1 in float32, then - 1
        # not the 0.3.0 contract's one rounding of the float64 sum and the bias
        assert not same_bits(c, (seq_matmul(x, w.T) + b.double()).float())
    else:
        want = (seq_matmul(x, w.T) + b.double()).float()
        assert same_bits(c, want)
        assert c[0, 0, 0].item() == 2.0 ** -30        # 1 + 2^-30 - 1: the bias joins the float64 sum
    assert c[0, 1, 0].item() == -1.0                  # P + 1 = P (float32 and float64), - P, - 1
    for i in range(2):
        part = sh.run(lin, x[i:i + 1].contiguous(), w, b, executor="cpu")
        assert same_bits(part, c[i:i + 1])
    sh.golden(gid("linear/bias", contract), c)


@pytest.mark.semantics("SEM-LINEAR-5")
def test_linear_one_dim_input_uses_the_fallback():
    x, w = sh.seeded(3, seed=19), sh.seeded(4, 3, seed=20)
    fn = sh.native(lin_nobias, x, w, executor="cpu")
    c = fn(x, w)
    assert c.dtype == torch.float32 and c.shape == (4,)
    assert same_bits(c, sh.run(lin_nobias, x, w).float())
    rep = fn.executor.last.report
    assert any("linear" in f["ops"] for f in rep.fallbacks)

    def strict(x: Tensor[3], w: Tensor[4, 3]):
        return ops.linear(x, w)

    from truestar.compiler.runtime import FallbackNotAllowed
    with pytest.raises(FallbackNotAllowed):
        g = truestar.native(executor=CompiledExecutor("cpu", "float32", allow_fallback=False))(strict)
        g(x, w)


# ============================================================================= quant_linear

GROUP, NOUT, KIN = 32, 4, 64


def _int4_leaves(seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.randint(0, 16, (NOUT, KIN), generator=g)
    zero = torch.randint(0, 16, (NOUT, KIN // GROUP), generator=g).to(torch.uint8)
    scale = (torch.rand(NOUT, KIN // GROUP, generator=g) * 0.1 + 0.01).half()
    ug = u.view(NOUT, KIN // GROUP, GROUP)
    data = (ug[..., :GROUP // 2] | (ug[..., GROUP // 2:] << 4)).to(torch.uint8).reshape(NOUT, KIN // 2)
    return u, zero, scale, data


@pytest.mark.semantics("SEM-QUANT_LINEAR-1")
def test_quant_linear_spec_strings():
    from truestar.quant import formats as QF
    for s in ("int8", "int8_dyn", "int4:g32", "int4:g64", "int4:g128", "int4:g32:zp", "INT4:G64:ZP",
              "fp8_e4m3:channel", "fp8_e4m3:tensor", "fp8_e5m2:channel", "fp8_e5m2:tensor", "fp8_e4m3:b128",
              "nf4", "affine4:g32", "affine3:g0:d2"):
        QF.parse(s)
    _, _, scale, data = _int4_leaves()
    x = sh.seeded(3, KIN, seed=1)
    for spec, msg in (("int3:g7", "unknown format"), ("int4:g48", "INT4 group must be"),
                      ("nvfp4", "scale must be torch.uint8"), ("mxfp4", "scale must be torch.uint8"),
                      ("int4:g128", "not a multiple of 128")):
        e = ref_raises(qlin, x, data, scale, spec, cls=FrontendShapeError, code="shape_mismatch")
        assert msg in str(e), (spec, str(e))


@pytest.mark.semantics("SEM-QUANT_LINEAR-2")
def test_quant_linear_leaf_layout_refusals():
    u, zero, scale, data = _int4_leaves()
    x = sh.seeded(3, KIN, seed=1)
    bad = [
        (qlin, (x, data, scale.float(), "int4:g32"), "scale must be"),
        (qlin, (x[:, :32].contiguous(), data, scale, "int4:g32"), "x must be float"),
        (qlin, (x.to(torch.int64), data, scale, "int4:g32"), "x must be float"),
        (qlin_zero, (x, data, scale, zero, sh.seeded(NOUT, seed=2), "int4:g32"), "takes no zero"),
        (qlin_zero, (x, data, scale, zero, sh.seeded(NOUT + 1, seed=2), "int4:g32:zp"), "bias must be"),
        (qlin_perm, (x, torch.zeros(NOUT, KIN, dtype=torch.int8), torch.ones(NOUT), torch.arange(KIN), "int8"),
         "an input permutation exists for int4 and affine"),
    ]
    for fn, ins, msg in bad:
        e = ref_raises(fn, *ins, cls=FrontendShapeError, code="shape_mismatch")
        assert msg in str(e), (msg, str(e))
    r = sh.run(qlin, sh.seeded(2, 5, KIN, seed=3), data, scale, "int4:g32")
    assert r.shape == (2, 5, NOUT)


@pytest.mark.semantics("SEM-QUANT_LINEAR-3")
def test_quant_linear_dequantization_formulas():
    u, zero, scale, data = _int4_leaves()
    x, bias = sh.seeded(3, KIN, seed=1), sh.seeded(NOUT, seed=2)
    srep = scale.double().repeat_interleave(GROUP, 1)
    w_zp = (u.double() - zero.double().repeat_interleave(GROUP, 1)) * srep
    r = sh.run(qlin_zero, x, data, scale, zero, bias, "int4:g32:zp")
    assert torch.equal(r, x.double() @ w_zp.T + bias.double())
    q = torch.where(u >= 8, u - 16, u)
    w_sym = q.double() * srep
    assert torch.equal(sh.run(qlin, x, data, scale, "int4:g32"), x.double() @ w_sym.T)
    perm = torch.randperm(KIN, generator=torch.Generator().manual_seed(4))
    w_perm = torch.empty_like(w_sym)
    w_perm[:, perm] = w_sym                      # kernel input k is model input perm[k]
    assert torch.equal(sh.run(qlin_perm, x, data, scale, perm, "int4:g32"), x.double() @ w_perm.T)
    g = torch.Generator().manual_seed(5)
    d8 = torch.randint(-128, 128, (NOUT, KIN), generator=g).to(torch.int8)
    s8 = torch.rand(NOUT, generator=g)
    w8 = d8.double() * s8.double()[:, None]
    assert torch.equal(sh.run(qlin, x, d8, s8, "int8"), x.double() @ w8.T)
    # int8_dyn: activations rounded per row to amax / 127 (rounded to float32) times an integer code
    sa = (x.double().abs().amax(dim=1) / 127.0).float().double()[:, None]
    xq = torch.round(x.double() / sa).clamp(-127, 127) * sa
    assert torch.equal(sh.run(qlin, x, d8, s8, "int8_dyn"), xq @ w8.T)


@pytest.mark.semantics("SEM-QUANT_LINEAR-4")
def test_quant_linear_cpu_is_reference_rounded_once():
    u, zero, scale, data = _int4_leaves()
    x, bias = sh.seeded(3, KIN, seed=1), sh.seeded(NOUT, seed=2)
    r = sh.run(qlin_zero, x, data, scale, zero, bias, "int4:g32:zp")
    c = sh.run(qlin_zero, x, data, scale, zero, bias, "int4:g32:zp", executor="cpu")
    assert c.dtype == torch.float32 and same_bits(c, r.float())
    eager = ops.quant_linear(x, data, scale, zero=zero, bias=bias, spec="int4:g32:zp")
    assert same_bits(eager, c)
    sh.golden("quant_linear/int4_g32_zp", c)


# ============================================================================= attention


def _qkv(seed=0, b=2, h=4, hk=2, L=6, S=9, d=16, dv=8):
    return (sh.seeded(b, h, L, d, seed=seed + 1), sh.seeded(b, hk, S, d, seed=seed + 2),
            sh.seeded(b, hk, S, dv, seed=seed + 3))


@pytest.mark.semantics("SEM-ATTENTION-1")
def test_attention_shapes_and_errors():
    q, k, v = sh.seeded(1, 2, 4, 8, seed=1), sh.seeded(1, 2, 5, 8, seed=2), sh.seeded(1, 2, 5, 3, seed=3)
    r = sh.run(att, q, k, v)
    assert r.shape == (1, 2, 4, 3) and r.dtype == torch.float64
    assert sh.run(att, sh.seeded(4, 8), sh.seeded(5, 8), sh.seeded(5, 3)).shape == (4, 3)
    bad = [((z(2, 4, 8), z(1, 2, 4, 8), z(1, 2, 4, 8)), "same rank"),
           ((z(8), z(8), z(8)), "same rank"),
           ((z(1, 2, 4, 8), z(1, 2, 4, 4), z(1, 2, 4, 8)), "embedding dims differ"),
           ((z(1, 2, 4, 8), z(1, 2, 5, 8), z(1, 2, 4, 8)), "sequence lengths differ"),
           ((z(1, 4, 4, 8), z(1, 2, 4, 8), z(1, 2, 4, 8)), "broadcast")]
    for ins, msg in bad:
        e = ref_raises(att, *ins, cls=FrontendShapeError, code="shape_mismatch")
        assert msg in str(e)
    e = ref_raises(att_mask, z(1, 2, 4, 8), z(1, 2, 5, 8), z(1, 2, 5, 8), z(4, 4, dtype=torch.bool),
                   cls=FrontendShapeError, code="shape_mismatch")
    assert "broadcast" in str(e)


@pytest.mark.semantics("SEM-ATTENTION-2")
def test_attention_gqa():
    q, k, v = _qkv()
    r = sh.run(att_gqa, q, k, v)
    want = F.scaled_dot_product_attention(q.double(), k.double().repeat_interleave(2, dim=1),
                                          v.double().repeat_interleave(2, dim=1))
    assert torch.allclose(r, want, rtol=0, atol=1e-13)
    e = ref_raises(att_gqa, z(1, 4, 4, 8), z(1, 3, 4, 8), z(1, 3, 4, 8), cls=FrontendShapeError,
                   code="shape_mismatch")
    assert "multiple of the kv" in str(e)


def _manual_attention(q, k, v, scale, keep=None, add=None):
    s = (q.double() @ k.double().transpose(-2, -1)) * scale
    if keep is not None:
        s = torch.where(keep, s, torch.full_like(s, -math.inf))
    if add is not None:
        s = s + add.double()
    m = s.amax(-1, keepdim=True)
    e = torch.exp(s - m)
    return (e / e.sum(-1, keepdim=True)) @ v.double()


@pytest.mark.semantics("SEM-ATTENTION-3")
def test_attention_reference_formula_mask_kinds_and_causal_alignment():
    q, k, v = sh.seeded(1, 2, 5, 4, seed=4), sh.seeded(1, 2, 3, 4, seed=5), sh.seeded(1, 2, 3, 4, seed=6)
    keep = torch.ones(5, 3, dtype=torch.bool).tril()           # top left: query i sees keys 0 .. i
    assert torch.allclose(sh.run(att_causal, q, k, v), _manual_attention(q, k, v, 0.5, keep), atol=1e-14)
    assert torch.allclose(sh.run(att_sdpa, q, k, v), sh.run(att_causal, q, k, v), atol=0)
    q2 = sh.seeded(1, 2, 2, 4, seed=7)
    assert torch.allclose(sh.run(att_causal, q2, k, v), _manual_attention(q2, k, v, 0.5, keep[:2]), atol=1e-14)
    bm = torch.rand(5, 3, generator=torch.Generator().manual_seed(1)) > 0.4
    bm[:, 0] = True
    assert torch.allclose(sh.run(att_mask, q, k, v, bm), _manual_attention(q, k, v, 0.5, bm), atol=1e-14)
    am = sh.seeded(1, 1, 5, 3, seed=8)
    assert torch.allclose(sh.run(att_mask, q, k, v, am), _manual_attention(q, k, v, 0.5, add=am), atol=1e-14)
    for s in (0.3, 0.0):
        assert torch.allclose(sh.run(att_scale, q, k, v, s), _manual_attention(q, k, v, s), atol=1e-14)


@pytest.mark.semantics("SEM-ATTENTION-4")
def test_attention_window():
    q, k, v = _qkv()
    i, j = torch.arange(6)[:, None], torch.arange(9)[None]
    keep = (j <= i) & (j > i - 3)
    r = sh.run(att_gqa_window, q, k, v)
    want = _manual_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), 0.3, keep)
    assert torch.allclose(r, want, atol=1e-14)
    q1, k1, v1 = sh.seeded(1, 1, 4, 4, seed=1), sh.seeded(1, 1, 4, 4, seed=2), sh.seeded(1, 1, 4, 4, seed=3)
    i, j = torch.arange(4)[:, None], torch.arange(4)[None]
    win = (j <= i) & (j > i - 2)
    bm = torch.ones(4, 4, dtype=torch.bool)
    bm[3, 3] = False
    assert torch.allclose(sh.run(att_window_mask, q1, k1, v1, bm), _manual_attention(q1, k1, v1, 0.5, win & bm),
                          atol=1e-14)
    am = sh.seeded(4, 4, seed=9)
    want = _manual_attention(q1, k1, v1, 0.5, add=torch.where(win, am.double(), -math.inf))
    assert torch.allclose(sh.run(att_window_mask, q1, k1, v1, am), want, atol=1e-14)
    for fn in (att_window_nocausal, att_window_zero):
        ref_raises(fn, q1, k1, v1, code="type_error")
    with sh.raises_code("TS1813"):
        ops.attention(q1, k1, v1, window=2)


@pytest.mark.semantics("SEM-ATTENTION-5", "SEM-ATTENTION-6")
def test_attention_cpu_rows_independent_and_fully_masked_rows(contract):
    q, k, v = _qkv(seed=10)
    m = torch.rand(6, 9, generator=torch.Generator().manual_seed(2)) > 0.3
    m[:, 0] = True
    m[2] = False                                         # query row 2 sees no key
    c = sh.run(att_mask, q, k[:, :2].repeat(1, 2, 1, 1), v[:, :2].repeat(1, 2, 1, 1), m, executor="cpu")
    kk, vv = k[:, :2].repeat(1, 2, 1, 1), v[:, :2].repeat(1, 2, 1, 1)
    r = sh.run(att_mask, q, kk, vv, m)
    assert torch.isnan(c[:, :, 2]).all() and torch.isnan(r[:, :, 2]).all()
    keep = torch.ones(6, dtype=torch.bool)
    keep[2] = False
    assert (c[:, :, keep].double() - r[:, :, keep]).abs().max() <= 2e-6
    row = sh.run(att_mask, q[:, :, 4:5].contiguous(), kk, vv, m[4:5].contiguous(), executor="cpu")
    assert same_bits(row, c[:, :, 4:5])
    one = sh.run(att_mask, q[:1].contiguous(), kk[:1].contiguous(), vv[:1].contiguous(), m, executor="cpu")
    assert same_bits(one, c[:1])
    sh.golden(gid("attention/bool_mask", contract), c)
    # an additive mask of -inf over a whole row, on the reference
    am = torch.zeros(6, 9)
    am[1] = -math.inf
    assert torch.isnan(sh.run(att_mask, q, kk, vv, am)[:, :, 1]).all()


@pytest.mark.semantics("SEM-ATTENTION-5")
def test_attention_fully_masked_row_eager_matches_native():
    q, k, v = sh.seeded(1, 1, 3, 4, seed=1), sh.seeded(1, 1, 3, 4, seed=2), sh.seeded(1, 1, 3, 4, seed=3)
    m = torch.ones(3, 3, dtype=torch.bool)
    m[1] = False
    assert torch.isnan(ops.attention(q, k, v, mask=m)[0, 0, 1]).all()
    out = ops.attention(q, k, v, mask=m)
    assert not torch.isnan(out[0, 0, 0]).any() and not torch.isnan(out[0, 0, 2]).any()
    am = torch.zeros(3, 3)
    am[1] = -math.inf
    assert torch.isnan(ops.attention(q, k, v, mask=am)[0, 0, 1]).all()


@pytest.mark.semantics("SEM-ATTENTION-6")
def test_attention_cpu_causal_gqa_window_close_to_reference(contract):
    q, k, v = _qkv()
    c = sh.run(att_gqa_window, q, k, v, executor="cpu")
    r = sh.run(att_gqa_window, q, k, v)
    assert c.dtype == torch.float32 and (c.double() - r).abs().max() <= 2e-6
    sh.golden(gid("attention/gqa_causal_window", contract), c)


@pytest.mark.semantics("SEM-ATTENTION-7")
def test_attention_dropout_refused():
    q = sh.seeded(1, 1, 2, 4)
    ref_raises(att_dropout, q, q, q, cls=UnsupportedConstructError, code="unsupported_construct")


@pytest.mark.semantics("SEM-ATTENTION-7")
def test_attention_dtypes_checked():
    q = z(1, 2, 4, 8)
    ref_raises(att, q, z(1, 2, 4, 8, dtype=torch.float64), q, cls=FrontendShapeError)
    ref_raises(att_mask, q, q, q, z(4, 4, dtype=torch.int64), cls=FrontendShapeError)


# ============================================================================= conv2d


@pytest.mark.semantics("SEM-CONV2D-1", "SEM-CONV2D-2")
def test_conv2d_shapes_and_errors():
    x, w = sh.seeded(1, 4, 7, 8, seed=1), sh.seeded(4, 2, 3, 2, seed=2)
    r = sh.run(conv_geo, x, w)
    assert r.shape == (1, 4, 4, 6) and r.dtype == torch.float64
    bad = [((z(1, 3, 5, 5), z(2, 2, 3, 3), 1, 0, 1, 1), FrontendShapeError, "input channels"),
           ((z(1, 4, 5, 5), z(3, 2, 3, 3), 1, 0, 1, 2), FrontendShapeError, "not divisible by groups"),
           ((z(1, 1, 2, 2), z(1, 1, 3, 3), 1, 0, 1, 1), FrontendShapeError, "larger than the padded input"),
           ((z(1, 5, 5), z(1, 1, 3, 3), 1, 0, 1, 1), FrontendShapeError, "input must be [N, C, H, W]"),
           ((z(1, 1, 5, 5), z(1, 1, 3, 3), (1, 1, 1), 0, 1, 1), FrontendError, "pair of ints"),
           ((z(1, 1, 5, 5), z(1, 1, 3, 3), 1, "same", 1, 1), FrontendError, "pair of ints")]
    for ins, cls, msg in bad:
        e = ref_raises(conv_attrs, *ins, cls=cls)
        assert msg in str(e), (msg, str(e))
    e = ref_raises(conv_bias, z(1, 1, 5, 5), z(2, 1, 3, 3), z(3), cls=FrontendShapeError, code="shape_mismatch")
    assert "bias must be" in str(e)
    for name, (h, k, s, p, d) in {"plain": (9, 3, 1, 0, 1), "pad": (9, 3, 1, 2, 1), "stride": (9, 3, 2, 1, 1),
                                  "dil": (10, 3, 3, 1, 2)}.items():
        out = sh.run(conv_attrs, z(1, 1, h, h), z(1, 1, k, k), s, p, d, 1)
        assert out.shape[-1] == (h + 2 * p - d * (k - 1) - 1) // s + 1, name


@pytest.mark.semantics("SEM-CONV2D-3")
@pytest.mark.parametrize("stride,padding,dilation", [(0, 0, 1), (-1, 0, 1), (1, -1, 1), (1, 0, 0)])
def test_conv2d_geometry_range_refused(stride, padding, dilation):
    ref_raises(conv_attrs, z(1, 1, 5, 5), z(1, 1, 3, 3), stride, padding, dilation, 1, cls=FrontendError)


@pytest.mark.semantics("SEM-CONV2D-4", "SEM-CONV2D-6")
def test_conv2d_reference_formula():
    x, w, b = sh.seeded(2, 4, 6, 7, seed=3), sh.seeded(6, 2, 3, 2, seed=4), sh.seeded(6, seed=5)

    def cg(x, w, b):
        return ops.conv2d(x, w, b, stride=(2, 1), padding=(1, 2), dilation=(2, 1), groups=2)

    r = sh.run(cg, x, w, b)
    want = F.conv2d(x.double(), w.double(), b.double(), (2, 1), (1, 2), (2, 1), 2)
    assert torch.allclose(r, want, rtol=0, atol=1e-13)
    assert torch.allclose(r, nested_conv(x, w, b, (2, 1), (1, 2), (2, 1), 2), rtol=0, atol=1e-13)


def _conv_pad_operands():
    x, w, b = sh.seeded(2, 2, 5, 6, seed=21), sh.seeded(3, 2, 3, 3, seed=22), sh.seeded(3, seed=23)
    # output channel 0, image 0, pixel (1, 1) reads x[0, :, 0:3, 0:3]; with w[0] = 1 the nested sum is
    # (1 + P) + (-P + 1) = 0 in float64, a flat sequential sum over (c, u, v) would give 1
    x[0, :, 0:3, 0:3] = 0.0
    x[0, 0, 0, 0], x[0, 0, 0, 1], x[0, 1, 0, 0], x[0, 1, 0, 1] = 1.0, P60, -P60, 1.0
    w[0] = 1.0
    b[0] = 0.0
    w[2, 0, 0, 0] = math.inf               # padded taps read +0: 0 * inf = NaN on the top row and left column
    return x, w, b


@pytest.mark.semantics("SEM-CONV2D-5")
def test_conv2d_cpu_order_bias_and_padding(contract):
    x, w, b = _conv_pad_operands()
    c = sh.run(conv_pad, x, w, b, executor="cpu")
    want = cpu_conv(x, w, b, (1, 1), (1, 1), (1, 1), 1, contract)
    nan = torch.isnan(want)
    assert torch.equal(torch.isnan(c), nan)
    assert torch.equal(f32_bits(c)[~nan], f32_bits(want)[~nan])
    # the planted taps: one float32 accumulator over (c, u, v) gives 1, the nested float64 sums 0
    assert c[0, 0, 1, 1].item() == (1.0 if contract == "float32" else 0.0)
    assert torch.isnan(c[:, 2, 0]).all() and torch.isnan(c[:, 2, :, 0]).all()
    r = sh.run(conv_pad, x, w, b)
    assert torch.isnan(r[:, 2, 0]).all()
    sh.golden(gid("conv2d/pad1_nested", contract), torch.where(nan, torch.zeros_like(c), c))


@pytest.mark.semantics("SEM-CONV2D-5", "SEM-CONV2D-6")
def test_conv2d_cpu_strided_dilated_grouped(contract):
    x, w = sh.seeded(1, 4, 7, 8, seed=24), sh.seeded(4, 2, 3, 2, seed=25)
    c = sh.run(conv_geo, x, w, executor="cpu")
    assert same_bits(c, cpu_conv(x, w, None, (2, 1), (1, 0), (1, 2), 2, contract))
    sh.golden(gid("conv2d/stride_dilation_groups", contract), c)


def _conv_order_operands():
    """Planted taps whose sums depend on the order and on the accumulator (w = 1, 2 channels, 1 x 2
    kernel, so output (n, 0, 0, 0) sums x[n, 0, 0, 0], x[n, 0, 0, 1], x[n, 1, 0, 0], x[n, 1, 0, 1]
    in the contract's (c, u, v) order):
    image 0, [P, -P, 1, 0]: (c, u, v) gives 1; channel innermost (u, v, c), as an im2col over
    channels last orders it, gives P + 1 = P, - P, + 0 = 0.
    image 1, [1, T, T, 0] (T = 2^-24): a float32 accumulator gives 1 (ties to even), the float64
    contract 1 + 2^-23.
    image 2, [1, P, -P, 1]: (c, u, v) and the nested float64 sums: float32 gives 1, nested float64
    (1 + P) + (-P + 1) gives 0."""
    x = torch.zeros(3, 2, 1, 2)
    x[0, :, 0, :] = torch.tensor([[P60, -P60], [1.0, 0.0]])
    x[1, :, 0, :] = torch.tensor([[1.0, T24], [T24, 0.0]])
    x[2, :, 0, :] = torch.tensor([[1.0, P60], [-P60, 1.0]])
    return x, torch.ones(1, 2, 1, 2)


@pytest.mark.semantics("SEM-CONV2D-5")
def test_conv2d_cpu_flat_order_and_accumulator_pinned(contract):
    x, w = _conv_order_operands()
    c = sh.run(conv_bias, x, w, torch.zeros(1), executor="cpu")
    assert same_bits(c, cpu_conv(x, w, torch.zeros(1), (1, 1), (0, 0), (1, 1), 1, contract))
    got = c[:, 0, 0, 0].tolist()
    if contract == "float32":
        assert got == [1.0, 1.0, 1.0]
    else:
        assert got == [1.0, 1.0 + 2 * T24, 0.0]
    # channel innermost (u, v, c) under the float32 contract: a GEMM over a channels last im2col
    xl = x.permute(0, 2, 3, 1).reshape(3, 4)
    chlast = R.matmul_array(xl.numpy(), np.ones((4, 1), np.float32))[:, 0].tolist()
    assert chlast[0] == 0.0 and got[0] == 1.0
    sh.golden(gid("conv2d/order_planted", contract), c)


# ============================================================================= conv_transpose2d


@pytest.mark.semantics("SEM-CONV_TRANSPOSE2D-1")
def test_conv_transpose2d_shapes_and_errors():
    x, w, b = sh.seeded(1, 2, 3, 4, seed=1), sh.seeded(2, 3, 3, 3, seed=2), sh.seeded(3, seed=3)
    assert sh.run(convt, x, w, b).shape == (1, 3, 6, 8)
    r = sh.run(convt_attrs, sh.seeded(1, 4, 3, 3, seed=4), sh.seeded(4, 1, 3, 3, seed=5), 1, 0, 0, 2, 1)
    assert r.shape == (1, 2, 5, 5)
    e = ref_raises(convt_attrs, z(1, 1, 3, 3), z(1, 1, 3, 3), 2, 0, 2, 1, 1, code="type_error")
    assert "smaller than the stride" in str(e)
    ref_raises(convt_attrs, z(1, 2, 3, 3), z(3, 1, 3, 3), 1, 0, 0, 1, 1, cls=FrontendShapeError, code="shape_mismatch")
    ref_raises(convt_attrs, z(2, 3, 3), z(2, 1, 3, 3), 1, 0, 0, 1, 1, cls=FrontendShapeError, code="shape_mismatch")


@pytest.mark.semantics("SEM-CONV_TRANSPOSE2D-1")
def test_conv_transpose2d_negative_output_refused():
    ref_raises(convt_attrs, z(1, 1, 3, 3), z(1, 1, 3, 3), 1, 3, 0, 1, 1, cls=FrontendShapeError)


@pytest.mark.semantics("SEM-CONV_TRANSPOSE2D-2")
def test_conv_transpose2d_reference_formula():
    x, w, b = sh.seeded(2, 2, 3, 4, seed=6), sh.seeded(2, 3, 3, 3, seed=7), sh.seeded(3, seed=8)
    r = sh.run(convt, x, w, b)
    want = F.conv_transpose2d(x.double(), w.double(), b.double(), 2, 1, 1)
    assert torch.allclose(r, want, rtol=0, atol=1e-13)


@pytest.mark.semantics("SEM-CONV_TRANSPOSE2D-3")
def test_conv_transpose2d_cpu_bias_after_rounding(contract):
    x, w, b = sh.seeded(2, 2, 3, 4, seed=6), sh.seeded(2, 3, 3, 3, seed=7), sh.seeded(3, seed=8)
    c = sh.run(convt, x, w, b, executor="cpu")
    s = nested_conv_transpose(x, w, (2, 2), (1, 1), (1, 1), (1, 1))
    once = (s + b.double()[None, :, None, None]).float()
    if contract == "float32":
        s32 = flat_conv_transpose32(x, w, (2, 2), (1, 1), (1, 1), (1, 1))
        want = torch.from_numpy(R.add32(s32.numpy(), b.numpy()[None, :, None, None]))
        assert same_bits(c, want)                                      # the float32 sum, then + bias
        assert not same_bits(c, s.float() + b.float()[None, :, None, None])   # not the 0.3.0 bits
    else:
        want = s.float() + b.float()[None, :, None, None]             # two roundings
        assert same_bits(c, want)
    assert not same_bits(c, once)                                      # not the one rounding of conv2d's 0.3.0 form
    sh.golden(gid("conv_transpose2d/s2_p1_op1", contract), c)


# ============================================================================= max_pool2d


@pytest.mark.semantics("SEM-MAX_POOL2D-1")
def test_max_pool2d_shapes_and_errors():
    x = sh.seeded(1, 2, 7, 8, seed=1)
    assert sh.run(maxpool, x).shape == (1, 2, 4, 4)
    assert sh.run(maxpool_attrs, x, 2, None, 0).shape == (1, 2, 3, 4)
    assert sh.run(maxpool_attrs, x, (3, 2), (1, 2), (1, 1)).shape == (1, 2, 7, 5)
    e = ref_raises(maxpool_attrs, x, 2, None, 2, cls=FrontendShapeError, code="shape_mismatch")
    assert "at most half the kernel" in str(e)
    ref_raises(maxpool_attrs, z(1, 6, 6), 2, None, 0, cls=FrontendShapeError, code="shape_mismatch")
    ref_raises(maxpool_attrs, x, (2, 2, 2), None, 0, code="type_error")


@pytest.mark.semantics("SEM-MAX_POOL2D-1")
def test_max_pool2d_window_larger_than_input_refused():
    ref_raises(maxpool_attrs, z(1, 1, 6, 6), 7, None, 0, cls=FrontendShapeError)


@pytest.mark.semantics("SEM-MAX_POOL2D-1")
@pytest.mark.parametrize("k,s,p", [(0, None, 0), (2, 0, 0), (2, None, -1)])
def test_max_pool2d_geometry_range_refused(k, s, p):
    ref_raises(maxpool_attrs, z(1, 1, 6, 6), k, s, p, cls=FrontendError)


def _maxpool_operands():
    x = sh.seeded(2, 3, 7, 8, seed=31)
    x[0, 0, 0:2, 0:2] = torch.tensor([[-0.0, 0.0], [-0.0, -0.0]])     # window (0, 0): -0 first, +0 present
    x[0, 0, 0:3, 0:3] = torch.where(torch.arange(9).reshape(3, 3) < 4, x[0, 0, 0:3, 0:3], -1.0 - x[0, 0, 0:3, 0:3].abs())
    x[0, 0, 0:2, 0:2] = torch.tensor([[-0.0, 0.0], [-0.0, -0.0]])
    x[0, 1, 3, 3] = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)[0]
    x[0, 2] = -math.inf
    return x


@pytest.mark.semantics("SEM-MAX_POOL2D-2", "SEM-MAX_POOL2D-3", "SEM-MAX_POOL2D-4", "SEM-MAX_POOL2D-5")
def test_max_pool2d_cpu_specials():
    x = _maxpool_operands()
    c = sh.run(maxpool, x, executor="cpu")
    r = sh.run(maxpool, x).float()
    assert f32_bits(c[0, 0, 0, 0]).item() == 0                          # +0 wins the zero tie
    nan = torch.isnan(r)
    assert torch.equal(torch.isnan(c), nan)
    assert torch.isnan(c[0, 1, 1:3, 1:3]).all() and nan.sum() == 4
    assert all(v == QNAN for v in f32_bits(c)[nan].tolist())
    assert (c[0, 2] == -math.inf).all()
    tie = torch.zeros_like(c, dtype=torch.bool)
    tie[0, 0, 0, 0] = True
    ok = ~nan & ~tie
    assert torch.equal(f32_bits(c)[ok], f32_bits(r)[ok])               # the max is exact
    sh.golden("max_pool2d/k3_s2_p1", c)


@pytest.mark.semantics("SEM-MAX_POOL2D-4")
def test_max_pool2d_reference_zero_tie():
    r = sh.run(maxpool, _maxpool_operands())
    assert f32_bits(r[0, 0, 0, 0].float()).item() == 0


# ============================================================================= avg_pool2d


@pytest.mark.semantics("SEM-AVG_POOL2D-1")
def test_avg_pool2d_arguments():
    assert sh.run(avgpool, sh.seeded(2, 3, 6, 9)).shape == (2, 3, 2, 3)
    for x, k, code in ((z(1, 1, 6, 6), 4, "shape_mismatch"), (z(1, 6, 6), 2, "shape_mismatch"),
                       (z(1, 1, 6, 6), 0, "type_error"), (z(1, 1, 6, 6), (2, 2), "type_error")):
        ref_raises(avgpool_k, x, k, code=code)


@pytest.mark.semantics("SEM-AVG_POOL2D-2")
def test_avg_pool2d_reference_divisor():
    x = sh.seeded(2, 3, 6, 9, seed=41)
    r = sh.run(avgpool, x)
    want = x.double().reshape(2, 3, 2, 3, 3, 3).sum(dim=(3, 5)) / 9.0
    assert torch.allclose(r, want, rtol=1e-15, atol=1e-16)
    assert torch.allclose(r, F.avg_pool2d(x.double(), 3), rtol=1e-15, atol=1e-16)


def _avg_operands():
    x = sh.seeded(2, 3, 6, 9, seed=42)
    x[0, 0, 0:3, 3:6] = -0.0                                          # all -0: +0
    x[0, 1, 0, 0], x[0, 1, 1, 1] = math.inf, -math.inf               # +inf and -inf: NaN
    x[0, 1, 4, 4] = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)[0]
    x[0, 2, 0:3, 0:3] = math.inf
    return x


@pytest.mark.semantics("SEM-AVG_POOL2D-3", "SEM-ADAPTIVE_AVG_POOL2D-3", "SEM-ADAPTIVE_AVG_POOL2D-4")
def test_avg_pool2d_cpu_two_order_free_passes():
    x = _avg_operands()
    c = sh.run(avgpool, x, executor="cpu")
    want = two_pass_avg(x, 2, 3)
    assert torch.equal(f32_bits(c), f32_bits(want))
    assert f32_bits(c[0, 0, 0, 1]).item() == 0
    assert math.isnan(c[0, 1, 0, 0]) and f32_bits(c[0, 1, 1, 1]).item() == QNAN
    assert c[0, 2, 0, 0] == math.inf
    sh.golden("avg_pool2d/k3", c)


# ============================================================================= adaptive pools


@pytest.mark.semantics("SEM-ADAPTIVE_AVG_POOL2D-1", "SEM-ADAPTIVE_MAX_POOL2D-1")
def test_adaptive_pool_shapes_and_errors():
    x = sh.seeded(2, 3, 7, 10, seed=51)
    for fn in (aavg_size, amax_size):
        assert sh.run(fn, x, (3, 4)).shape == (2, 3, 3, 4)
        assert sh.run(fn, x, 2).shape == (2, 3, 2, 2)
        assert sh.run(fn, x[0].contiguous(), 2).shape == (3, 2, 2)
        assert sh.run(fn, sh.seeded(1, 1, 3, 3), 5).shape == (1, 1, 5, 5)   # more cells than inputs
        ref_raises(fn, z(6, 6), 2, cls=FrontendShapeError, code="shape_mismatch")
        ref_raises(fn, x, (1, 2, 3), code="type_error")


@pytest.mark.semantics("SEM-ADAPTIVE_AVG_POOL2D-1", "SEM-ADAPTIVE_MAX_POOL2D-1")
def test_adaptive_pool_zero_output_size():
    out = sh.run(aavg_size, z(1, 1, 6, 6), 0)
    assert out.shape == (1, 1, 0, 0)
    for fn in (aavg_size, amax_size):
        assert sh.run(fn, z(1, 1, 6, 6), (0, 2)).shape == (1, 1, 0, 2)
        assert sh.run(fn, z(1, 1, 6, 6), 0, executor="cpu").shape == (1, 1, 0, 0)
        ref_raises(fn, z(1, 1, 6, 6), -1, cls=FrontendShapeError)


@pytest.mark.semantics("SEM-ADAPTIVE_AVG_POOL2D-2", "SEM-ADAPTIVE_MAX_POOL2D-2")
def test_adaptive_pool_reference_windows():
    x = sh.seeded(2, 3, 7, 10, seed=52)
    r = sh.run(aavg, x)
    assert torch.allclose(r, F.adaptive_avg_pool2d(x.double(), (3, 4)), rtol=1e-15, atol=1e-16)
    for i, (r0, r1) in enumerate(adaptive_windows(7, 3)):
        for j, (c0, c1) in enumerate(adaptive_windows(10, 4)):
            cell = x.double()[..., r0:r1, c0:c1]
            assert torch.allclose(r[..., i, j], cell.sum(dim=(-2, -1)) / cell[0, 0].numel(), rtol=1e-15)
    m = sh.run(amax_pool, x)
    assert torch.equal(m, F.adaptive_max_pool2d(x.double(), (2, 3)))


@pytest.mark.semantics("SEM-ADAPTIVE_AVG_POOL2D-3", "SEM-ADAPTIVE_AVG_POOL2D-4")
def test_adaptive_avg_pool2d_cpu_two_order_free_passes():
    x = sh.seeded(2, 3, 7, 10, seed=53)
    x[0, 0, 0, :3] = torch.tensor([2.0 ** 40, 1.0, -2.0 ** 40])
    x[1, 1, 3:5, 5:8] = -0.0
    c = sh.run(aavg, x, executor="cpu")
    assert torch.equal(f32_bits(c), f32_bits(two_pass_avg(x, 3, 4)))
    r = sh.run(aavg, x)
    # cell (0, 0) holds 2^40, 1, -2^40 in its first row: the 1 is lost, the mean is off by 1 / 9
    assert (r[0, 0, 0, 0] - c[0, 0, 0, 0].double()).item() == pytest.approx(1.0 / 9.0, abs=1e-6)
    assert (c[1].double() - r[1]).abs().max() <= 1e-6
    sh.golden("adaptive_avg_pool2d/7x10_to_3x4", c)


def _amax_operands():
    x = sh.seeded(1, 3, 5, 7, seed=54)
    x[0, 0, 0:3, 0:3] = -1.0
    x[0, 0, 0, 0], x[0, 0, 1, 1] = -0.0, 0.0                          # zero tie, -0 first
    x[0, 1, 0, 1] = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)[0]
    x[0, 1, 2, 0] = torch.tensor([0xFFC00123 - (1 << 32)], dtype=torch.int32).view(torch.float32)[0]
    return x


@pytest.mark.semantics("SEM-ADAPTIVE_MAX_POOL2D-2", "SEM-ADAPTIVE_MAX_POOL2D-3")
def test_adaptive_max_pool2d_cpu_first_maximum_and_payloads():
    x = _amax_operands()
    c = sh.run(amax_pool, x, executor="cpu")
    r = sh.run(amax_pool, x).float()
    bits = sh.as_bits(c[0, 1])
    assert bits[0] == 0x7FC00001 and bits[3] == 0xFFC00123            # the first NaN of the window, bit for bit
    nan = torch.isnan(r)
    assert torch.equal(torch.isnan(c), nan)
    assert torch.equal(c[~nan], r[~nan])
    sh.golden("adaptive_max_pool2d/5x7_to_2x3", c[:, 1:])


@pytest.mark.semantics("SEM-ADAPTIVE_MAX_POOL2D-3")
@pytest.mark.parametrize("ex", ["ref", pytest.param("cpu", marks=pytest.mark.xfail(
    strict=True, reason="BUG-CON-3: the compiled adaptive_max_pool2d returns the first zero of a tie"))])
def test_adaptive_max_pool2d_zero_tie(ex):
    c = sh.run(amax_pool, _amax_operands(), executor=ex)
    assert f32_bits(c[0, 0, 0, 0].float()).item() == 0
