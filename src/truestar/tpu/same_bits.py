"""The cross vendor mode's kernels on a TPU: the same bits as the NVIDIA and AMD GPUs.

The GPU kernels of `K.compile(k, "cuda", deterministic=True, math="round_once", order_free=True,
portable_tensor_cores=True)` (docs/CROSS_VENDOR.md) compute a result that is a function of the
inputs only. This module computes that function in JAX on integer arrays (`ieeeint`), so a TPU
(or any XLA device) gives the same bits:

| part of the mode | here |
|---|---|
| float32 add, multiply, divide, fused multiply add | `ieeeint` on the bits, one IEEE rounding each |
| round once exp and sigmoid | `truestar.kernel.roundonce`'s own float64 sequences, run on `ieeeint.F64Ops` |
| order free row sums | the integer grid sum of `kernel/ordersum.py`, int64 |
| exact tensor core blocks (float16, bfloat16, TF32 dots) | the digits of `kernel/tcexact.py`; the integer digit products run as int8 matrix products with int32 results (the TPU's matrix unit), the fixed order rounding in `ieeeint` |
| float32 contraction (no tensor cores) | the FMA chain in increasing K order of the GPU `tl.dot`, one `fma32` per term |

No float unit of the device takes part in a value: inputs enter as bits and outputs leave as bits.
Kernels take and return NumPy arrays of the case's dtype (bfloat16 as uint16 bits).

Cases: the kernel case matrix (`kernel/rocm_cases.py`) names. `CASES` maps each implemented case
to its function; all 19 cases are implemented.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from . import ieeeint as S
from .ieeeint import F32, F64, U64, _c

import jax  # noqa: E402  (ieeeint switched on 64 bit types)
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

_FMT = {"float32": S.F32, "float16": S.F16, "bfloat16": S.BF16}
_NP_BITS = {"float32": np.uint32, "float16": np.uint16, "bfloat16": np.uint16}
_ZERO = _c(0)


# ---------------------------------------------------------------------------- bits in and out

def bits_in(x, dtype: str):
    """A NumPy array of dtype (bfloat16 given as uint16 bits or a torch tensor) as uint64 bits.

    Args:
        x: NumPy array or CPU torch tensor holding values of `dtype`; bfloat16 as a NumPy uint16 array
            of bit patterns or as a torch bfloat16 tensor.
        dtype: str, one of "float32", "float16", "bfloat16".
    Returns:
        JAX uint64 array of the same shape, each element the zero extended bit pattern of x.
    """
    if hasattr(x, "numpy"):                       # a torch tensor
        import torch
        if x.dtype == torch.bfloat16:
            x = x.view(torch.int16).numpy().view(np.uint16)
        else:
            x = x.numpy()
    a = np.ascontiguousarray(x)
    return jnp.asarray(a.view(_NP_BITS[dtype]).astype(np.uint64))


def to_f32(b, dtype: str):
    """float32 bits of b given in dtype (exact widening).

    Args:
        b: uint64 JAX array of bit patterns in the format of `dtype`.
        dtype: str, "float32" (b is returned unchanged), "float16" or "bfloat16".
    Returns:
        uint64 JAX array of float32 bit patterns, same shape as b.
    """
    return b if dtype == "float32" else S.convert(b, _FMT[dtype], F32)


def from_f32(b, dtype: str):
    """dtype bits of float32 bits b, rounded to nearest even.

    Args:
        b: uint64 JAX array of float32 bit patterns.
        dtype: str, "float32" (b is returned unchanged), "float16" or "bfloat16".
    Returns:
        uint64 JAX array of bit patterns in the format of `dtype`, same shape as b.
    """
    return b if dtype == "float32" else S.convert(b, F32, _FMT[dtype])


def bits_out(b, dtype: str) -> np.ndarray:
    """NumPy array of the dtype's bit width holding the bits b.

    Args:
        b: array of bit patterns of `dtype` (a uint64 JAX array here).
        dtype: str, "float32" (gives uint32) or "float16" / "bfloat16" (gives uint16).
    Returns:
        NumPy array of the same shape with dtype uint32 or uint16.
    """
    return np.asarray(b).astype(_NP_BITS[dtype])


# ---------------------------------------------------------------------------- float32 helpers

def add32(a, b):
    """float32 a + b, one rounding.

    Args:
        a: uint64 JAX array of float32 bit patterns.
        b: uint64 JAX array of float32 bit patterns, broadcastable with a.
    Returns:
        uint64 JAX array of float32 bit patterns of the rounded sum.
    """
    return S.add(a, b, F32)


def sub32(a, b):
    """float32 a - b, one rounding.

    Args:
        a: uint64 JAX array of float32 bit patterns.
        b: uint64 JAX array of float32 bit patterns, broadcastable with a.
    Returns:
        uint64 JAX array of float32 bit patterns of the rounded difference.
    """
    return S.sub(a, b, F32)


def mul32(a, b):
    """float32 a * b, one rounding.

    Args:
        a: uint64 JAX array of float32 bit patterns.
        b: uint64 JAX array of float32 bit patterns, broadcastable with a.
    Returns:
        uint64 JAX array of float32 bit patterns of the rounded product.
    """
    return S.mul(a, b, F32)


def div32(a, b):
    """float32 a / b, one rounding (div_rn).

    Args:
        a: uint64 JAX array of float32 bit patterns, the dividend.
        b: uint64 JAX array of float32 bit patterns, the divisor, broadcastable with a.
    Returns:
        uint64 JAX array of float32 bit patterns of the rounded quotient.
    """
    return S.div(a, b, F32)


def relu32(v):
    """maximum(v, 0.0) with -0 below +0 and NaN kept.

    Args:
        v: uint64 JAX array of float32 bit patterns.
    Returns:
        uint64 JAX array of the same shape: v where v is positive or NaN, else the bits of +0.0.
    """
    pos = S.cmp_key(v, F32) > 0
    keep = pos | S.is_nan(v, F32)
    return jnp.where(keep, v, _ZERO)


def pow2_32(e):
    """float32 bits of 2**e for e in the normal range.

    Args:
        e: integer scalar or integer array of exponents, expected in [-126, 127]; not checked.
    Returns:
        uint64 JAX array of float32 bit patterns of 2**e, the shape of e.
    """
    return ((jnp.asarray(e, S.I64) + 127).astype(U64)) << _c(23)


def round_once(name: str, x32):
    """float32 bits of roundonce `name` of float32 bits x32: the float64 sequence of
    kernel/roundonce.py on ieeeint, rounded once to float32.

    Args:
        name: str, a function name `truestar.kernel.roundonce.evaluate` accepts (this module uses "exp"
            and "sigmoid").
        x32: uint64 JAX array of float32 bit patterns.
    Returns:
        uint64 JAX array of float32 bit patterns, same shape as x32.
    """
    from truestar.kernel import roundonce as R
    F = S.F64Ops()
    x = S.SF(S.convert(x32, F32, F64))
    y = R.evaluate(F, name, x)
    r = R.round64(F, y, "float32")
    return S.convert(r.b, F64, F32)


def row_max32(x):
    """Row maximum of float32 bits along the last axis (exact; NaN propagates).

    Args:
        x: uint64 JAX array of float32 bit patterns, at least one dimension.
    Returns:
        uint64 JAX array of float32 bit patterns, the shape of x with the last axis kept as size 1;
        the float32 quiet NaN for a row holding a NaN.
    """
    k = S.cmp_key(x, F32)
    km = jnp.max(k, axis=-1, keepdims=True)
    b = jnp.where(km >= 0, km.astype(U64), _c(1 << 31) | (-km).astype(U64))
    nan = jnp.any(S.is_nan(x, F32), axis=-1, keepdims=True)
    return jnp.where(nan, _c(F32.qnan), b)


PRECISION_BITS = 39
_SHIFT_UP = PRECISION_BITS - 24


def order_free_sum(x, axis=-1):
    """kernel/ordersum.py's order free sum of float32 bits (keepdims), in integers.

    Args:
        x: array of float32 bit patterns (converted with `ieeeint.u64`).
        axis: int, the axis summed, default -1.
    Returns:
        uint64 JAX array of float32 bit patterns, the shape of x with `axis` kept as size 1. A NaN, or
        both infinities, in a row gives the quiet NaN; one infinity gives that infinity.
    """
    x = S.u64(x)
    e = ((x >> _c(23)) & _c(0xFF)).astype(S.I64)
    mant = (x & _c(0x7FFFFF)).astype(S.I64)
    neg = ((x >> _c(31)) & _c(1)) == 1
    ee = jnp.maximum(e, 1)
    m = jnp.where(e > 0, mant | 0x800000, mant)
    fin = e != 0xFF
    emax = jnp.max(jnp.where(fin, ee, 1), axis=axis, keepdims=True)
    sh = ee - emax + _SHIFT_UP
    up = sh >= 0
    q_up = m << jnp.clip(sh, 0, 62)
    s = jnp.clip(-sh, 1, 62)
    hi = m >> s
    rem = m & ((1 << s) - 1)
    half = 1 << (s - 1)
    rnd = hi + ((rem > half) | ((rem == half) & ((hi & 1) == 1))).astype(S.I64)
    q = jnp.where(up, q_up, rnd)
    q = jnp.where(fin, q, 0)
    q = jnp.where(neg, -q, q)
    total = jnp.sum(q, axis=axis, keepdims=True)
    isnan = (e == 0xFF) & (mant != 0)
    nan = jnp.sum(isnan, axis=axis, keepdims=True)
    pinf = jnp.sum(x == _c(0x7F800000), axis=axis, keepdims=True)
    ninf = jnp.sum(x == _c(0xFF800000), axis=axis, keepdims=True)
    f = S.from_int(total, F32)
    L = emax - 126 - PRECISION_BITS
    low = L < -126
    a = jnp.where(low, L + 64, L)
    r = mul32(f, pow2_32(a))
    r = jnp.where(low, mul32(r, _c(S.bits_of(2.0 ** -64, F32))), r)
    r = jnp.where(total == 0, _ZERO, r)
    r = jnp.where(ninf > 0, _c(0xFF800000), r)
    r = jnp.where(pinf > 0, _c(0x7F800000), r)
    return jnp.where((nan > 0) | ((pinf > 0) & (ninf > 0)), _c(F32.qnan), r)


# ---------------------------------------------------------------------------- exact blocks

_RN_BITS = 0x4B400000              # float32 1.5 * 2**23
DIGIT_W = S.bits_of(2.0 ** -7, F32)
HEADROOM = S.bits_of(1.0078125, F32)
TOP, EXP_LO, EXP_HI, KB = 7, -119, 129, 64


def round_tf32(b):
    """float32 bits rounded to TF32 (10 fraction bits) to nearest even, as the kernels do it.

    Args:
        b: array of float32 bit patterns (converted with `ieeeint.u64`).
    Returns:
        uint64 JAX array of float32 bit patterns with the low 13 fraction bits zero, same shape as b.
    """
    u = S.u64(b)
    u = (u + _c(4095) + ((u >> _c(13)) & _c(1))) & _c(0xFFFFE000)
    return u & _c(0xFFFFFFFF)


def _digits(t):
    """The three int digits of float32 bits t, |t| < 127.01, as tcexact.digits cuts them."""
    rn = _c(_RN_BITS)
    out = []
    for p in range(3):
        r = add32(t, rn)
        out.append((r.astype(S.I64) - _RN_BITS).astype(jnp.int8))
        if p < 2:
            t = mul32(sub32(t, sub32(r, rn)), _c(S.bits_of(128.0, F32)))
    return out


def _block_digits(a, axis):
    """(digits, exponents) of float32 bits a along its K axis (1: rows of A, 0: columns of B)."""
    absb = a & _c(0x7FFFFFFF)
    mx = jnp.max(absb, axis=axis)                     # max |a| (bits order = value order)
    v = mul32(mx, _c(HEADROOM))
    e = jnp.clip(((v >> _c(23)) & _c(255)).astype(S.I64) - 126, EXP_LO, EXP_HI)
    sc = pow2_32(TOP - e)
    t = mul32(a, sc[:, None] if axis == 1 else sc[None, :])
    return _digits(t), e


def _idot(x, y):
    return jnp.dot(x, y, preferred_element_type=jnp.int32)


def exact_block(a, b):
    """One K block (a [M, 64], b [64, N] float32 bits of float16/bfloat16/TF32 values) as float32
    bits, the result tcexact.emulate_block gives.

    Args:
        a: uint64 JAX array [M, 64] of float32 bit patterns, the left operand.
        b: uint64 JAX array [64, N] of float32 bit patterns, the right operand.
    Returns:
        uint64 JAX array [M, N] of float32 bit patterns of the block product.
    """
    da, ea = _block_digits(a, 1)
    db, eb = _block_digits(b, 0)
    f0 = _idot(da[0], db[0])
    f1 = _idot(da[0], db[1]) + _idot(da[1], db[0])
    f2 = _idot(da[0], db[2]) + _idot(da[1], db[1]) + _idot(da[2], db[0])
    f0, f1, f2 = (S.from_int(f.astype(S.I64), F32) for f in (f0, f1, f2))
    w = _c(DIGIT_W)
    s = add32(mul32(f2, w), f1)
    s = add32(mul32(s, w), f0)
    return mul32(mul32(s, pow2_32(ea - TOP)[:, None]), pow2_32(eb - TOP)[None, :])


def exact_matmul(a, b):
    """a [M, K] @ b [K, N] (float32 bits) in K blocks of 64, added in increasing K order to a
    float32 accumulator starting at zero (tcexact.emulate_matmul).

    Args:
        a: uint64 JAX array [M, K] of float32 bit patterns of float16/bfloat16/TF32 values.
        b: uint64 JAX array [K, N] of float32 bit patterns of float16/bfloat16/TF32 values. K need not
            be a multiple of 64; both are padded with zero bits.
    Returns:
        uint64 JAX array [M, N] of float32 bit patterns.
    """
    M, K = a.shape
    N = b.shape[1]
    pad = (-K) % KB
    if pad:
        a = jnp.pad(a, ((0, 0), (0, pad)))
        b = jnp.pad(b, ((0, pad), (0, 0)))
    nb = (K + pad) // KB
    ab = a.reshape(M, nb, KB).transpose(1, 0, 2)
    bb = b.reshape(nb, KB, N)

    def step(acc, blk):
        return add32(acc, exact_block(*blk)), None

    acc, _ = lax.scan(step, jnp.zeros((M, N), U64), (ab, bb))
    return acc


DET_K_CHUNK, DET_K_MIN = 512, 1024    # kernel/triton_backend.py det_k_chunk


def fma_chain(a, b):
    """a [M, K] @ b [K, N] (float32 bits) as one fused multiply add chain per output in increasing
    K order from zero: the float32 tl.dot of the deterministic mode.

    Args:
        a: uint64 JAX array [M, K] of float32 bit patterns.
        b: uint64 JAX array [K, N] of float32 bit patterns.
    Returns:
        uint64 JAX array [M, N] of float32 bit patterns.
    """
    M, K = a.shape
    N = b.shape[1]

    def step(k, acc):
        return S.fma32(lax.dynamic_slice_in_dim(a, k, 1, 1), lax.dynamic_slice_in_dim(b, k, 1, 0), acc)

    return lax.fori_loop(0, K, step, jnp.zeros((M, N), U64))


def fma_matmul(a, b):
    """The deterministic strict float32 contraction (det_k_chunk): K up to 1024 is one chain; a
    longer K is summed in chunks of 512, each a chain from zero, the chunk sums added left to right
    to a total starting at zero.

    Args:
        a: uint64 JAX array [M, K] of float32 bit patterns.
        b: uint64 JAX array [K, N] of float32 bit patterns.
    Returns:
        uint64 JAX array [M, N] of float32 bit patterns.
    """
    K = a.shape[1]
    if K <= DET_K_MIN:
        return fma_chain(a, b)
    tot = jnp.zeros((a.shape[0], b.shape[1]), U64)
    for k0 in range(0, K, DET_K_CHUNK):
        tot = add32(tot, fma_chain(a[:, k0:k0 + DET_K_CHUNK], b[k0:k0 + DET_K_CHUNK]))
    return tot


# ---------------------------------------------------------------------------- the cases

def pointwise(x, dtype):
    """y = x * sigmoid(x).

    Args:
        x: uint64 JAX array of bit patterns of `dtype`, any shape.
        dtype: str, "float32", "float16" or "bfloat16".
    Returns:
        uint64 JAX array of bit patterns of `dtype`, same shape as x.
    """
    x32 = to_f32(x, dtype)
    return from_f32(mul32(x32, round_once("sigmoid", x32)), dtype)


def softmax(x, dtype):
    """Row softmax: x - row max, round once exp, order free row sum, one float32 division.

    Args:
        x: uint64 JAX array of bit patterns of `dtype`; rows along the last axis.
        dtype: str, "float32", "float16" or "bfloat16".
    Returns:
        uint64 JAX array of bit patterns of `dtype`, same shape as x.
    """
    x32 = to_f32(x, dtype)
    d = sub32(x32, row_max32(x32))
    e = round_once("exp", d)
    return from_f32(div32(e, order_free_sum(e)), dtype)


def row_sum(x, dtype):
    """Order free sum of each row.

    Args:
        x: uint64 JAX array of bit patterns of `dtype`; rows along the last axis.
        dtype: str, "float32", "float16" or "bfloat16".
    Returns:
        uint64 JAX array of bit patterns of `dtype`, the shape of x without its last axis.
    """
    return from_f32(order_free_sum(to_f32(x, dtype))[..., 0], dtype)


def linear(x, w, b, dtype, tf32=False, rows=256):
    """relu(x @ w.T + b), in row chunks of `rows` (memory).

    Args:
        x: uint64 JAX array [M, K] of bit patterns of `dtype`, the input rows.
        w: uint64 JAX array [N, K] of bit patterns of `dtype`, the weight.
        b: uint64 JAX array [N] of bit patterns of `dtype`, the bias.
        dtype: str, "float32", "float16" or "bfloat16". Half precision uses `exact_matmul`, float32
            uses `fma_matmul`.
        tf32: bool, default False; when True (with float32) x and w are rounded to TF32 and the product
            uses `exact_matmul`.
        rows: int, rows of x per chunk, default 256.
    Returns:
        uint64 JAX array [M, N] of bit patterns of `dtype`.
    """
    x32, w32, b32 = (to_f32(v, dtype) for v in (x, w, b))
    exact = dtype != "float32" or tf32
    if tf32:
        x32, w32 = round_tf32(x32), round_tf32(w32)
    wt = w32.T
    mm = jax.jit(exact_matmul if exact else fma_matmul)
    outs = []
    for i in range(0, x32.shape[0], rows):
        acc = mm(x32[i:i + rows], wt)
        outs.append(from_f32(relu32(add32(acc, b32[None, :])), dtype))
    return jnp.concatenate(outs, axis=0)


def conv3x3(x, w, dtype, stride=1, rows=2048):
    """relu(conv2d(x, w)), 3x3, padding 1, no bias, as the implicit GEMM of kernel/triton_conv.py
    in tap mode: K runs over the 9 kernel taps (row major), each over the channels in order; half
    precision in exact blocks of 64 (one tap's 64 channels), float32 as one FMA chain over K.

    Args:
        x: uint64 JAX array [N, C, H, W] of bit patterns of `dtype`.
        w: uint64 JAX array [O, C, 3, 3] of bit patterns of `dtype`.
        dtype: str, "float32", "float16" or "bfloat16".
        stride: int, the stride in both spatial dimensions, default 1.
        rows: int, rows of the GEMM (output pixels) per chunk, default 2048.
    Returns:
        uint64 JAX array [N, O, OH, OW] of bit patterns of `dtype`, OH = (H - 1) // stride + 1 and
        OW likewise.
    """
    x32, w32 = to_f32(x, dtype), to_f32(w, dtype)
    Nb, C, H, W = x.shape
    O = w.shape[0]
    OH, OW = (H + 2 - 3) // stride + 1, (W + 2 - 3) // stride + 1
    xp = jnp.pad(x32, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = []
    for u in range(3):
        for v in range(3):
            win = xp[:, :, u:u + stride * (OH - 1) + 1:stride, v:v + stride * (OW - 1) + 1:stride]
            cols.append(win.transpose(0, 2, 3, 1).reshape(Nb * OH * OW, C))
    a = jnp.concatenate(cols, axis=1)                                  # [M, 9 C], K = tap * C + c
    b = w32.transpose(2, 3, 1, 0).reshape(9 * C, O)                    # [9 C, O]
    mm = jax.jit(exact_matmul if dtype != "float32" else fma_chain)
    outs = [relu32(mm(a[i:i + rows], b)) for i in range(0, a.shape[0], rows)]
    y = jnp.concatenate(outs, axis=0).reshape(Nb, OH, OW, O).transpose(0, 3, 1, 2)
    return from_f32(y, dtype)


NEG_INF32 = 0xFF800000
PSUM_SHIFT = 40          # triton_backend PSUM_SCALE = 2**40


def block_psum(pr):
    """triton_backend._ts_psum of float32 bits pr [rows, BN] (0 <= p <= 1 or NaN): each weight
    cut toward zero to the grid 2**-40, the integers added in int64, the total rounded once to
    float32 and scaled back by 2**-40.

    Args:
        pr: uint64 JAX array [rows, BN] of float32 bit patterns of the softmax weights.
    Returns:
        uint64 JAX array [rows] of float32 bit patterns; the quiet NaN for a row holding a NaN.
    """
    pp = S.unpack(pr, F32)
    sh = pp.e + PSUM_SHIFT
    qi = jnp.where(sh >= 0, S.shl(pp.m, jnp.clip(sh, 0, 63)), S.shr(pp.m, jnp.clip(-sh, 0, 64))).astype(S.I64)
    qi = jnp.where(pp.sign == 1, -qi, qi)
    tot = jnp.sum(qi, axis=1)
    r = mul32(S.from_int(tot, F32), _c(S.bits_of(2.0 ** -PSUM_SHIFT, F32)))
    return jnp.where(jnp.any(pp.nan, axis=1), _c(F32.qnan), r)


def _max32(a, b):
    out = jnp.where(S.cmp_key(b, F32) > S.cmp_key(a, F32), b, a)
    return jnp.where(S.is_nan(a, F32) | S.is_nan(b, F32), _c(F32.qnan), out)


def attention_head(q, k, v, dtype, causal, scale32, BN=64):
    """One head of softmax(q k^T * scale [causal]) v (float32 bits [S, D]) as the round once
    online softmax of triton_backend's attention loop: key blocks of BN in order.

    Args:
        q: uint64 JAX array [S, D] of float32 bit patterns, the queries.
        k: uint64 JAX array [S, D] of float32 bit patterns, the keys; S must be a multiple of BN.
        v: uint64 JAX array [S, D] of float32 bit patterns, the values.
        dtype: str, the case dtype. Not "float32" means exact blocks for both products, with the
            softmax weights rounded to `dtype` before the product with v; "float32" means FMA chains.
        causal: bool, when True key j is masked out for query i < j.
        scale32: uint64 scalar, float32 bit pattern of the score scale.
        BN: int, keys per block, default 64.
    Returns:
        uint64 JAX array [S, D] of float32 bit patterns.
    """
    S_, D = q.shape
    exact = dtype != "float32"
    m = jnp.full((S_,), NEG_INF32, U64)
    l = jnp.zeros((S_,), U64)
    acc = jnp.zeros((S_, D), U64)
    ri = jnp.arange(S_)[:, None]
    nb = S_ // BN
    kbs, vbs = k.reshape(nb, BN, D), v.reshape(nb, BN, D)

    def block(carry, xs):
        m, l, acc = carry
        kb, vb, n0 = xs
        dot = exact_block(q, kb.T) if exact else fma_chain(q, kb.T)
        s = mul32(dot, scale32)
        if causal:
            s = jnp.where(n0 + jnp.arange(BN)[None, :] <= ri, s, _c(NEG_INF32))
        mnew = _max32(m, row_max32(s)[:, 0])
        msafe = jnp.where(mnew == _c(NEG_INF32), _ZERO, mnew)
        alpha = round_once("exp", sub32(m, msafe))
        pr = round_once("exp", sub32(s, msafe[:, None]))
        l = S.fma32(l, alpha, block_psum(pr))
        if exact:
            ph = to_f32(from_f32(pr, dtype), dtype)
            acc = S.fma32(acc, alpha[:, None], exact_block(ph, vb))
        else:
            acc = lax.fori_loop(0, BN, lambda j, a2: S.fma32(lax.dynamic_slice_in_dim(pr, j, 1, 1),
                                                             lax.dynamic_slice_in_dim(vb, j, 1, 0), a2),
                                mul32(acc, alpha[:, None]))
        return (mnew, l, acc), None

    (m, l, acc), _ = lax.scan(block, (m, l, acc), (kbs, vbs, jnp.arange(nb) * BN))
    inv = div32(jnp.full_like(l, _c(S.bits_of(1.0, F32))), l)
    return mul32(acc, inv[:, None])


def attention(q, k, v, dtype, causal=True):
    """[B, H, S, D] attention of kernel/rocm_cases._attention in the cross vendor mode.

    Args:
        q: uint64 JAX array [B, H, S, D] of bit patterns of `dtype`, the queries.
        k: uint64 JAX array [B, H, S, D] of bit patterns of `dtype`, the keys.
        v: uint64 JAX array [B, H, S, D] of bit patterns of `dtype`, the values.
        dtype: str, "float32", "float16" or "bfloat16". The key block is 64 at half precision and 32
            for float32; S must be a multiple of it. The scale is D**-0.5 rounded to float32.
        causal: bool, causal mask, default True.
    Returns:
        uint64 JAX array [B, H, S, D] of bit patterns of `dtype`.
    """
    B, H, S_, D = q.shape
    q32, k32, v32 = (to_f32(t, dtype) for t in (q, k, v))
    scale32 = _c(S.bits_of(float(np.float32(D ** -0.5)), F32))
    # key block: triton_backend._attention_blocks gives 64 at half precision and 32 for float32 (head
    # dim 64, full mask, every vendor); the block is pinned in round once attention (bits_pinned)
    bn = 64 if dtype != "float32" else 32
    fn = jax.jit(lambda a, b, c: attention_head(a, b, c, dtype, causal, scale32, BN=bn))
    out = [[fn(q32[b, h], k32[b, h], v32[b, h]) for h in range(H)] for b in range(B)]
    return from_f32(jnp.stack([jnp.stack(r) for r in out]), dtype)


def maxpool3x3_s2(x, dtype):
    """3x3 window, stride 2, padding 1 (pad = -inf), over [N, C, H, W].

    Args:
        x: uint64 JAX array [N, C, H, W] of bit patterns of `dtype`.
        dtype: str, "float32", "float16" or "bfloat16".
    Returns:
        uint64 JAX array [N, C, OH, OW] of bit patterns of `dtype`, OH = (H - 1) // 2 + 1 and OW
        likewise.
    """
    x32 = to_f32(x, dtype)
    k = S.cmp_key(x32, F32)
    ninf = jnp.iinfo(jnp.int64).min
    kp = jnp.pad(k, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=ninf)
    H, W = x.shape[2], x.shape[3]
    OH, OW = (H + 2 - 3) // 2 + 1, (W + 2 - 3) // 2 + 1
    best = None
    for u in range(3):
        for v in range(3):
            win = kp[:, :, u:u + 2 * OH:2, v:v + 2 * OW:2]
            best = win if best is None else jnp.maximum(best, win)
    out = jnp.where(best >= 0, best.astype(U64), _c(1 << 31) | (-best).astype(U64))
    return from_f32(out, dtype)


def _case_fns() -> Dict[str, Callable]:
    return {
        "pointwise_float32": lambda xs: pointwise(xs["x"], "float32"),
        "pointwise_float16": lambda xs: pointwise(xs["x"], "float16"),
        "softmax_float32": lambda xs: softmax(xs["x"], "float32"),
        "softmax_float16": lambda xs: softmax(xs["x"], "float16"),
        "row_sum_16384_float32": lambda xs: row_sum(xs["x"], "float32"),
        "linear_1024_float32": lambda xs: linear(xs["x"], xs["w"], xs["b"], "float32"),
        "linear_1024_tf32": lambda xs: linear(xs["x"], xs["w"], xs["b"], "float32", tf32=True),
        "linear_1024_float16": lambda xs: linear(xs["x"], xs["w"], xs["b"], "float16"),
        "linear_1024_bfloat16": lambda xs: linear(xs["x"], xs["w"], xs["b"], "bfloat16"),
        "linear_4096_float16": lambda xs: linear(xs["x"], xs["w"], xs["b"], "float16", rows=128),
        "linear_m16_k8192_float32": lambda xs: linear(xs["x"], xs["w"], xs["b"], "float32"),
        "linear_m16_k8192_float32_det": lambda xs: linear(xs["x"], xs["w"], xs["b"], "float32"),
        "maxpool3x3_s2_float32": lambda xs: maxpool3x3_s2(xs["x"], "float32"),
        "attention_causal_d64_float16": lambda xs: attention(xs["q"], xs["k"], xs["v"], "float16"),
        "attention_causal_d128_float16": lambda xs: attention(xs["q"], xs["k"], xs["v"], "float16"),
        "attention_d64_float32": lambda xs: attention(xs["q"], xs["k"], xs["v"], "float32", causal=False),
        "conv3x3_float16": lambda xs: conv3x3(xs["x"], xs["w"], "float16"),
        "conv3x3_float32": lambda xs: conv3x3(xs["x"], xs["w"], "float32"),
        "conv3x3_s2_float16": lambda xs: conv3x3(xs["x"], xs["w"], "float16", stride=2),
    }


CASES = _case_fns()
DTYPE = {n: ("bfloat16" if "bfloat16" in n else "float16" if "float16" in n else "float32") for n in CASES}


def run_case(name: str, xs_bits: dict) -> np.ndarray:
    """Output of case `name` as NumPy bits of its dtype; xs_bits maps input names to uint64 bits.

    Args:
        name: str, a key of `CASES`.
        xs_bits: dict from the case's input names ("x", "w", "b", "q", "k", "v") to uint64 arrays of
            bit patterns of the case dtype, as `bits_in` gives them.
    Returns:
        NumPy array of uint32 (float32) or uint16 (float16, bfloat16) bit patterns.
    """
    return bits_out(CASES[name](xs_bits), DTYPE[name])
