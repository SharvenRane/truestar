"""Compiled ``fused_cross_entropy`` (EW-12; the IR op and its semantics are in ir/fused_ce.py).

Forward on CUDA: one Triton program per row of logits computes
``log(sum(exp(logits - max))) + max - logits[target]`` in chunks of at most ``CHUNK`` classes
(an online max and sum, so any class count fits), without materializing the [N, C]
log_softmax. The arithmetic is float32 for float32 and narrower logits and float64 for float64;
the per row losses are summed in that precision and rounded once to the logits dtype.
Offsets are 64 bit and both strides are honored, so a non contiguous or very large logits
tensor is read in place.

The backward is emitted as standard IR ops (``softmax(logits) - one_hot``) that the compiler
fuses normally (the grad rule is in ir/fused_ce.py).

CPU fallback: the same formulas through torch, float32 for float32 and narrower logits, float64
for float64.
"""

from __future__ import annotations

import torch

from ..ir import fused_ce as _ir

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None

CHUNK = 4096   # classes per step of the online max and sum


def _next_pow2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


if triton is not None:

    @triton.jit
    def _fused_ce_fwd(LOGITS, TARGET, LOSS, IGNORE, C, stride_n, stride_c, GRAD, INV, grad_stride_n,
                      BLOCK_C: tl.constexpr, F64: tl.constexpr, GRADS: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        tgt = tl.load(TARGET + row).to(tl.int64)
        counted = tgt != IGNORE
        hit = counted & (tgt >= 0) & (tgt < C)
        base = LOGITS + row * stride_n
        if F64:
            m = tl.full((), float("-inf"), tl.float64)
            s = tl.zeros((), tl.float64)
        else:
            m = tl.full((), float("-inf"), tl.float32)
            s = tl.zeros((), tl.float32)
        nan_seen = tl.zeros((), tl.int32)
        for start in range(0, C, BLOCK_C):
            offs = start + tl.arange(0, BLOCK_C).to(tl.int64)
            mask = offs < C
            x = tl.load(base + offs * stride_c, mask=mask, other=float("-inf"))
            x = x.to(tl.float64) if F64 else x.to(tl.float32)
            nan_seen += tl.sum((x != x).to(tl.int32), axis=0)
            m_new = tl.maximum(m, tl.max(x, axis=0))
            # a running max of -inf (every class so far -inf) would make exp(-inf - -inf) = NaN
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            s = s * tl.exp(m - m_safe) + tl.sum(tl.exp(x - m_safe), axis=0)
            m = m_new
        m_safe = tl.where(m == float("-inf"), 0.0, m)
        lse = tl.log(s) + m_safe
        x_t = tl.load(base + tl.where(hit, tgt, 0) * stride_c)
        x_t = x_t.to(tl.float64) if F64 else x_t.to(tl.float32)
        nll = lse - x_t
        nll = tl.where(nan_seen > 0, float("nan"), nll)
        nll = tl.where(hit, nll, 0.0)
        tl.store(LOSS + row, nll)
        if GRADS:
            # d loss / d logits of this row for a seed of 1: (softmax - one hot) * INV on a row whose
            # target is a class, 0 on every other row. A second pass in the same blocks, written to
            # GRAD (which may be LOGITS itself: a block is read before it is written).
            coef = tl.where(hit, tl.load(INV), 0.0)
            gbase = GRAD + row * grad_stride_n
            for start in range(0, C, BLOCK_C):
                offs = start + tl.arange(0, BLOCK_C).to(tl.int64)
                mask = offs < C
                x = tl.load(base + offs * stride_c, mask=mask, other=float("-inf"))
                x = x.to(tl.float64) if F64 else x.to(tl.float32)
                p = tl.exp(x - lse)
                p = tl.where(offs == tgt, p - 1.0, p)
                g = p * coef
                tl.store(gbase + offs, g.to(GRAD.dtype.element_ty), mask=mask)


def _acc_dtype(dt: torch.dtype) -> torch.dtype:
    return torch.float64 if dt == torch.float64 else torch.float32


def fused_cross_entropy(logits: torch.Tensor, target: torch.Tensor, reduction: str,
                        ignore_index: int) -> torch.Tensor:
    """Forward only: returns the 0 dim loss in ``logits``' dtype. Used by INDEX_IMPLS in runtime.py."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"fused_cross_entropy: reduction must be 'mean' or 'sum', got {reduction!r}")
    N, C = logits.shape
    acc = _acc_dtype(logits.dtype)
    if triton is not None and logits.device.type == "cuda":
        nll = torch.empty(N, dtype=acc, device=logits.device)
        if N:
            block = min(CHUNK, _next_pow2(C))
            _fused_ce_fwd[(N,)](logits, target, nll, int(ignore_index), C,
                                logits.stride(0), logits.stride(1), nll, nll, 0, BLOCK_C=block,
                                F64=acc == torch.float64, GRADS=False,
                                num_warps=max(1, min(8, block // 256)),
                                enable_fp_fusion=False)
        counted = target != ignore_index
    else:
        with torch.no_grad():
            nll, counted = _ir.rows(logits.to(acc), target, int(ignore_index))
    return _ir.reduce_rows(nll, counted, reduction).to(logits.dtype)


# ----------------------------------------------------------------------------- linear + cross entropy
# Compiled ``linear_cross_entropy`` (ir/fused_ce.py): the logits are never held whole. The rows are
# walked in blocks of ``block_rows(C)`` rows, in increasing order; per block
#
#   1. ``_lce_gemm``: the block's logits ``x_blk w^T + b`` into a float32 workspace ``[rows, C]``;
#   2. ``_fused_ce_fwd`` (the EW-12 row kernel above, one program per row): the online max and sum
#      over the classes in ascending chunks gives the row's loss; with ``grads`` a second pass over
#      the same chunks writes ``(softmax - one hot) / count`` over the workspace;
#   3. with ``grads``: ``dx_blk = g w`` (each row of dx is owned by its block), then ``dw += g^T x_blk``
#      and ``db += sum of g``, accumulated in float32 block after block.
#
# Every output element is written by one program per launch, every sum inside a program runs in an
# order fixed by the tile table (a function of the dtype only), and the blocks follow each other in
# row order with a block size that depends on the class count only: no atomics, no split chosen from
# the data or the GPU, so the bits are the same on every call, and a row's loss and dx do not depend
# on the batch it is in. float32 products are IEEE (``input_precision="ieee"``) unless the program
# allows TF32; 16 bit operands multiply in their dtype and accumulate in float32.
#
# 16 bit operands: the logits accumulate in float32 and are not rounded to 16 bits; the gradient of
# the logits is stored in the operands' dtype for the two gradient products as ``(softmax - one hot)
# * LOW_SCALE`` (float16: 256, so a probability down to 2.4e-7 is a normal float16 number whatever the
# row count; the unscaled ``/ count`` would be subnormal below 6e-5 * count), and the products'
# float32 accumulators are multiplied by ``1 / (count * LOW_SCALE)`` before they are stored. dw is
# accumulated in float32 over the blocks and rounded once.
#
# float32 products on Lumen's GEMM: Triton's IEEE float32 ``tl.dot`` runs on the CUDA cores from a
# generic block layout, and the three products here measured 0.56x to 0.68x of torch's head plus loss
# on an RTX 5070 Ti (2026-11-28, scripts/bench_linear_ce.py). So when the program follows PyTorch's
# precision (``Options.cublas``, the name kept from the removed cuBLAS route) and asks for strict
# float32, the three products of a block run on Lumen's strict float32 GEMM (lumen/gemm_f32.py: the
# declared FMA chain; dw, whose A is the block's gradient read transposed, in the fixed split order
# of an A stored [K, M]) wherever Lumen takes the operands, else ``_lce_gemm``; the blocks, the row
# kernel, the order of the blocks and the float64 check are the same. 16 bit operands, TF32 and
# float64 always run ``_lce_gemm``.
#
# Memory above the outputs: the workspace (``WORK_ELEMENTS`` logits, 64 MiB in float32), for 16 bit
# operands a second one in their dtype for the gradient and, when dw is 16 bit, its float32 accumulator.
#
# CPU: ``ir.fused_ce.linear_reference`` in float32 (float64 for float64), the same blocks of rows.

WORK_ELEMENTS = 1 << 24      # logits per block of rows
ROW_MULTIPLE = 64            # a block is a whole number of GEMM row tiles


def block_rows(classes: int) -> int:
    """Rows per block: a function of the class count only (never of the batch, the data or the GPU)."""
    rows = WORK_ELEMENTS // max(1, classes)
    return max(ROW_MULTIPLE, rows // ROW_MULTIPLE * ROW_MULTIPLE)


# (BM, BN, BK, warps, stages) of ``_lce_gemm`` per (dtype class, product): "logits" is [rows, C] summed
# over D, "dx" [rows, D] summed over C, "dw" [C, D] summed over the block's rows. One row per product
# because their shapes differ by orders of magnitude: dx has few output tiles and a very long sum, so
# it takes small tiles (enough programs to fill the GPU), dw has many tiles and a short sum.
GEMM_TILES = {
    ("low", "logits"): (64, 128, 32, 8, 3), ("low", "dx"): (32, 64, 32, 4, 3), ("low", "dw"): (64, 128, 32, 8, 3),
    ("f32", "logits"): (64, 64, 32, 4, 3), ("f32", "dx"): (32, 32, 32, 4, 3), ("f32", "dw"): (64, 64, 32, 4, 3),
    ("f64", "logits"): (32, 32, 16, 4, 2), ("f64", "dx"): (32, 32, 16, 4, 2), ("f64", "dw"): (32, 32, 16, 4, 2),
}


def gemm_config(dtype: torch.dtype, role: str = "logits"):
    """(BM, BN, BK, warps, stages) of ``_lce_gemm`` for one of the op's three products: a function of
    the dtype and the product only, so the order of every sum is fixed by the shapes."""
    key = "low" if dtype in (torch.float16, torch.bfloat16) else ("f64" if dtype == torch.float64 else "f32")
    return GEMM_TILES[(key, role)]


if triton is not None:

    @triton.jit
    def _lce_gemm(A, B, C, BIAS, SCALE, M, N, K, sa_m, sa_k, sb_n, sb_k, sc_m, sc_n,
                  HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, ACC: tl.constexpr, F64: tl.constexpr,
                  OVERFLOW: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
        """C[m, n] (+)= SCALE * sum over k of A[m, k] B[n, k] (+ BIAS[n]), k ascending in steps of
        BK, one accumulator per element (float32, float64 for float64 operands). One program per C
        tile. SCALE is one float32 on the device."""
        pm = tl.program_id(0).to(tl.int64)
        pn = tl.program_id(1).to(tl.int64)
        rm = pm * BM + tl.arange(0, BM).to(tl.int64)
        rn = pn * BN + tl.arange(0, BN).to(tl.int64)
        mm = rm < M
        mn = rn < N
        if F64:
            acc = tl.zeros((BM, BN), tl.float64)
        else:
            acc = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK).to(tl.int64)
            mk = rk < K
            a = tl.load(A + rm[:, None] * sa_m + rk[None, :] * sa_k, mask=mm[:, None] & mk[None, :], other=0.0)
            b = tl.load(B + rk[:, None] * sb_k + rn[None, :] * sb_n, mask=mk[:, None] & mn[None, :], other=0.0)
            if F64:
                acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
            else:
                acc = tl.dot(a, b, acc, input_precision=PREC)
        if HAS_BIAS:
            bias = tl.load(BIAS + rn, mask=mn, other=0.0)
            acc += bias[None, :].to(acc.dtype)
        if OVERFLOW > 0.0:
            # a result that rounds to infinity in the declared 16 bit dtype is infinite (not rounded)
            inf = tl.where(acc > 0, float("inf"), float("-inf"))
            acc = tl.where(tl.abs(acc) >= OVERFLOW, inf, acc)
        if HAS_SCALE:
            acc = acc * tl.load(SCALE).to(acc.dtype)
        ptr = C + rm[:, None] * sc_m + rn[None, :] * sc_n
        msk = mm[:, None] & mn[None, :]
        if ACC:
            acc += tl.load(ptr, mask=msk, other=0.0).to(acc.dtype)
        tl.store(ptr, acc.to(C.dtype.element_ty), mask=msk)


def _gemm(a, b, c, m, n, k, sa, sb, bias=None, acc=False, tf32=False, scale=None, overflow=0.0, role="logits"):
    """Launch ``_lce_gemm``: ``sa`` = (stride of A along m, along k), ``sb`` = (along n, along k)."""
    bm, bn, bk, warps, stages = gemm_config(a.dtype, role)
    f64 = a.dtype == torch.float64
    prec = "tf32" if tf32 and a.dtype == torch.float32 else "ieee"
    _lce_gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        a, b, c, bias if bias is not None else c, scale if scale is not None else c, m, n, k,
        sa[0], sa[1], sb[0], sb[1], c.stride(0), c.stride(1),
        HAS_BIAS=bias is not None, HAS_SCALE=scale is not None, ACC=acc, F64=f64, OVERFLOW=float(overflow),
        BM=bm, BN=bn, BK=bk, PREC=prec,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False)


LOW_SCALE = {torch.float16: 256.0, torch.bfloat16: 1.0}


def linear_workspace_bytes(x, w, grads: bool, out_dtype=None):
    """Bytes of each temporary the CUDA path allocates for these operands (meta tensors are fine)."""
    n_rows, classes = x.shape[0], w.shape[0]
    if n_rows == 0:
        return []
    rows = min(n_rows, block_rows(classes))
    low = x.dtype in LOW_SCALE
    acc = 8 if x.dtype == torch.float64 else 4
    out = [rows * classes * acc, n_rows * acc]
    if grads and low:
        out.append(rows * classes * x.element_size())
        if (out_dtype or x.dtype) in LOW_SCALE:
            out.append(w.numel() * 4)
    return out


def _lumen_mm(a, bm, out, b_layout: str, bias=None, residual=None) -> bool:
    """One strict float32 product of a block on Lumen's GEMM (lumen/gemm_f32.py: the declared
    ascending FMA chain, the same bits whatever the rows of the block); False where Lumen does not
    take the operands (the Triton product then runs)."""
    from ..lumen import gemm_f32
    from ..lumen.errors import LumenError
    try:
        gemm_f32.matmul(a, bm, b_layout=b_layout, bias=bias, residual=residual, out=out)
    except LumenError:
        return False
    return True


def _linear_triton(x, w, b, target, reduction, ignore_index, grads, tf32, out_dtype, logits_dtype, cublas=False):
    n_rows, d = x.shape
    classes = w.shape[0]
    acc = _acc_dtype(x.dtype)
    low = x.dtype in LOW_SCALE
    dev = x.device
    if x.stride(1) != 1:
        x = x.contiguous()
    if w.stride(1) != 1:
        w = w.contiguous()
    counted = target != ignore_index
    nll = torch.empty(n_rows, dtype=acc, device=dev)
    # 1 / max(count, 1) on the device (no host read: the step may be recorded into a CUDA graph)
    if reduction == "mean":
        inv = torch.reciprocal(torch.clamp(counted.sum().to(acc), min=1.0)).reshape(1)
    else:
        inv = torch.ones(1, dtype=acc, device=dev)
    rows = min(n_rows, block_rows(classes))
    work = torch.empty((rows, classes), dtype=acc, device=dev)
    gbuf = torch.empty((rows, classes), dtype=x.dtype, device=dev) if grads and low else work
    coef, scale = inv, None
    if grads and low:
        # the stored gradient of the logits is (softmax - one hot) * LOW_SCALE; the products undo it
        coef = torch.full((1,), LOW_SCALE[x.dtype], dtype=acc, device=dev)
        scale = inv / LOW_SCALE[x.dtype]
    dx = dw = db = dw_acc = None
    if grads:
        dx = torch.empty((n_rows, d), dtype=out_dtype, device=dev)
        dw = torch.empty((classes, d), dtype=out_dtype, device=dev)
        dw_acc = torch.empty((classes, d), dtype=torch.float32, device=dev) if out_dtype in LOW_SCALE else dw
        if b is not None:
            db = torch.empty((classes, 1), dtype=acc, device=dev)
            ones = torch.ones((1, rows), dtype=x.dtype, device=dev)
    block = min(CHUNK, _next_pow2(classes))
    lum = (x.dtype == torch.float32 and cublas and not tf32 and out_dtype == torch.float32
           and logits_dtype is None and scale is None)
    first = True
    for lo in range(0, n_rows, rows):
        hi = min(n_rows, lo + rows)
        m = hi - lo
        xb = x[lo:hi]
        # logits of the block: work[m, c] = sum_k x[m, k] w[c, k] (+ b[c])
        if not (lum and _lumen_mm(xb, w, work[:m], "nk", bias=b)):
            _gemm(xb, w, work, m, classes, d, (xb.stride(0), 1), (w.stride(0), 1), bias=b, tf32=tf32,
                  overflow=_ir.overflow_threshold(logits_dtype) if logits_dtype is not None else 0.0)
        _fused_ce_fwd[(m,)](work, target[lo:hi], nll[lo:hi], int(ignore_index), classes, work.stride(0), 1,
                            gbuf, coef, gbuf.stride(0), BLOCK_C=block, F64=acc == torch.float64, GRADS=grads,
                            num_warps=max(1, min(8, block // 256)), enable_fp_fusion=False)
        if grads:
            # dx[m, k] = sum_c g[m, c] w[c, k]
            if not (lum and _lumen_mm(gbuf[:m], w, dx[lo:hi], "kn")):
                _gemm(gbuf, w, dx[lo:hi], m, d, classes, (gbuf.stride(0), 1), (1, w.stride(0)), tf32=tf32,
                      scale=scale, role="dx")
            # dw[c, k] += sum_m g[m, c] x[m, k]
            if not (lum and _lumen_mm(gbuf[:m].t(), xb, dw_acc, "kn", residual=None if first else dw_acc)):
                _gemm(gbuf, xb, dw_acc, classes, d, m, (1, gbuf.stride(0)), (1, xb.stride(0)), acc=not first,
                      tf32=tf32, scale=scale, role="dw")
            if db is not None:
                _gemm(gbuf, ones, db, classes, 1, m, (1, gbuf.stride(0)), (1, 1), acc=not first, tf32=tf32,
                      scale=scale, role="dw")
        first = False
    loss = _ir.reduce_rows(nll, counted, reduction).to(out_dtype)
    if not grads:
        return [loss]
    if dw_acc is not dw:
        dw.copy_(dw_acc)
    out = [loss, dx, dw]
    if db is not None:
        out.append(db.reshape(classes).to(out_dtype))
    return out


def linear_cross_entropy(x, w, b, target, reduction: str, ignore_index: int, grads: bool = False,
                         tf32: bool = False, out_dtype=None, logits_dtype=None, cublas: bool = False):
    """[loss] or, with ``grads``, [loss, dx, dw(, db)] (the gradients for a seed of 1), every result
    in ``out_dtype`` (default: the dtype of x)."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"linear_cross_entropy: reduction must be 'mean' or 'sum', got {reduction!r}")
    dt = out_dtype or x.dtype
    if x.device.type == "meta":
        out = [torch.empty((), dtype=dt, device="meta")]
        if grads:
            out += [torch.empty(x.shape, dtype=dt, device="meta"), torch.empty(w.shape, dtype=dt, device="meta")]
            if b is not None:
                out.append(torch.empty(b.shape, dtype=dt, device="meta"))
        return out
    if triton is not None and x.device.type == "cuda" and x.shape[0] > 0:
        return _linear_triton(x, w, b, target, reduction, int(ignore_index), grads, tf32, dt, logits_dtype,
                              cublas)
    acc = torch.float64 if torch.float64 in (x.dtype, dt) else torch.float32
    with torch.no_grad():
        out = _ir.linear_reference(x.to(acc), w.to(acc), None if b is None else b.to(acc), target, reduction,
                                   int(ignore_index), grads, block_elements=WORK_ELEMENTS,
                                   logits_dtype=logits_dtype)
    return [o.to(dt) for o in out]


def linear_tolerance_length(x_shape, w_shape) -> int:
    """The longest sum of the op (for the kernel layer's growth factor)."""
    dims = [d if isinstance(d, int) else 4096 for d in (x_shape[0], w_shape[0], w_shape[1])]
    return max(dims)
