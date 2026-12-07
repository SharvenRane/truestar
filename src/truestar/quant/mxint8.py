"""MXFP4 rows whose block scales span at most 3 binades, as one exact int8 GEMM (opt in).

An MXFP4 operand row of K elements is K / 32 blocks; block j holds E2M1 values v (0, 0.5, 1, 1.5,
2, 3, 4, 6 and their negatives) and one E8M0 scale 2^E_j. The element's value is v 2^E_j, and
2 v is an integer c with |c| <= 12. Let E_min be the smallest exponent of the row's live blocks
(a live block has a nonzero scale and a nonzero element) and s_j = E_j - E_min. Then

    v 2^E_j = (c 2^s_j) 2^(E_min - 1),

so the whole row is one integer vector q = c 2^s_j times one power of two. q fits int8 exactly
when 12 2^s <= 127 for the row's span s = max_j s_j, which holds for s <= 3 (96) and fails for
s = 4 (192): ``SPAN_MAX`` = 3. A dot product of two such rows is

    sum_k a_k b_k = (sum_k qa_k qb_k) 2^(Ea_min + Eb_min - 2),

an int8 x int8 integer dot (|qa_k qb_k| <= 96 * 96 = 9216) times one power of two. With int32
accumulation it is exact for K <= (2^31 - 1) / 9216, i.e. 232,992 elements in whole blocks
(``K_CHUNK``); longer K is split into such chunks whose int32 results are added in int64.

Bit equality with ``fp4train.gemm`` (today's path: exact float64 block partials P_j times both
block scales, added block by block in float64, times the tensor scales, one cast to the output
dtype). For two eligible rows every term P_j 2^(Ea_j + Eb_j) is an integer multiple of
u = 2^(Ea_min + Eb_min - 2), and every partial sum of today's loop is bounded by the sum of the
terms' magnitudes, at most 9216 K u < 2^53 u. So each float64 addition of today's loop is exact
and it returns exactly I u, I the integer dot: the value this path forms (I is exact in float64
below 2^53, and the product by u is a power of two scaling in the normal range, since E8M0
exponents lie in [-127, 127]). Both then apply the same tensor scale multiply and the same single
cast, so the outputs have the same bits. A zero result is +0.0 on both (today's loop starts from
+0.0). An output whose A row or B row is not eligible is computed by today's path itself.

A row is not eligible (today's path computes its outputs) when its span is over 3, when any of its
block scales is NaN (E8M0 code 255: today's path returns NaN there and so does this one, by
running it; the quantizer refuses NaN and Inf input, ``fp4train.quantize``), infinite, negative,
not a power of two or outside 2^-127 .. 2^127. A row with no live block is eligible (q = 0).

Engines for the integer GEMM: ``torch._int_mm`` (int8 x int8 to int32) on the CPU, a Triton
``tl.dot`` int8 kernel with int32 accumulation on CUDA. Both are integer arithmetic, so the engine
cannot change a bit; ``stats["engine"]`` names the one that ran.

Use: ``gemm_int8_rows(a, b, out_dtype)`` for two ``fp4train.Operand`` of the ``mxfp4`` recipe, or
``fp4train.FP4TrainLinear(..., fmt="mxfp4", mx_int8=True)``, which also checks on the first step
of each shape that this path returned today's bits (``FP4TrainCheckError``, bar "int8 row path").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from .formats import F64, FormatError, pow2

try:  # pragma: no cover - not installed on CPU boxes
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None

ELEM_MAX = 12                                   # |2 v| for an E2M1 value v (6 is the largest)
SPAN_MAX = 3                                    # largest s with ELEM_MAX * 2^s <= 127
INT_MAX = ELEM_MAX << SPAN_MAX                  # 96
PROD_MAX = INT_MAX * INT_MAX                    # 9216
K_CHUNK = ((2 ** 31 - 1) // PROD_MAX) // 32 * 32   # 232992: one exact int32 accumulation
K_TOTAL_MAX = (2 ** 53 - 1) // PROD_MAX         # the int64 sum stays exact in float64
E_MIN, E_MAX = -127, 127                        # E8M0 exponents (code 255 is NaN)

assert ELEM_MAX << SPAN_MAX <= 127 < ELEM_MAX << (SPAN_MAX + 1)
assert K_CHUNK * PROD_MAX < 2 ** 31


@dataclass
class RowForm:
    """One operand as integer rows: ``ok`` [R] bool (the row is eligible), ``q`` int8 [R, K] (zero
    on rows that are not eligible), ``e`` int64 [R]: an eligible row's values are exactly
    q * 2^e. ``span`` [R] int64 is the row's block exponent span (-1 for a row with no live
    block, a large value for a row with an invalid scale)."""

    ok: torch.Tensor
    q: torch.Tensor
    e: torch.Tensor
    span: torch.Tensor


def _check_operand(op) -> None:
    rc = op.rc
    if rc.scale != "e8m0" or rc.codec.name != "e2m1":
        raise FormatError(f"the int8 row path takes MXFP4 operands (E2M1 elements, E8M0 scales), "
                          f"got the {rc.name} recipe; use fp4train.gemm")


def row_form(op) -> RowForm:
    """The int8 row form of an MXFP4 ``fp4train.Operand`` (module docstring)."""
    _check_operand(op)
    G = op.rc.block
    R, K = op.codes.shape
    nb = K // G
    dev = op.codes.device
    bs = op.bscale.to(F64)
    v = op.rc.codec.decode(op.codes).view(R, nb, G)              # exact E2M1 values
    c = (v * 2).to(torch.int16)                                  # exact integers in [-12, 12]
    nz = (c != 0).any(dim=2)                                     # [R, nb]
    bad_scale = torch.isnan(bs) | torch.isinf(bs) | (bs < 0)
    m, ex = torch.frexp(torch.where(bad_scale, torch.ones_like(bs), bs))
    E = ex.long() - 1                                            # bs = 2^E when m == 0.5
    pos = (bs > 0) & ~bad_scale
    bad_scale = bad_scale | (pos & ((m != 0.5) | (E < E_MIN) | (E > E_MAX)))
    live = pos & nz & ~bad_scale
    big = torch.full_like(E, 1 << 20)
    emin = torch.where(live, E, big).amin(dim=1)                  # [R]
    emax = torch.where(live, E, -big).amax(dim=1)
    any_live = live.any(dim=1)
    span = torch.where(any_live, emax - emin, torch.full_like(emin, -1))
    row_bad = bad_scale.any(dim=1)
    span = torch.where(row_bad, torch.full_like(span, 1 << 20), span)
    ok = ~row_bad & (span <= SPAN_MAX)
    emin = torch.where(any_live, emin, torch.zeros_like(emin))
    shift = torch.where(live, E - emin[:, None], torch.zeros_like(E))
    shift = torch.where(ok[:, None], shift, torch.zeros_like(shift)).clamp(0, SPAN_MAX)
    q = c * (1 << shift).to(torch.int16)[:, :, None]
    q = torch.where(live[:, :, None] & ok[:, None, None], q, torch.zeros_like(q))
    if bool((q.abs() > 127).any()):                              # cannot happen (SPAN_MAX)
        raise AssertionError("int8 row form out of range")
    q = q.view(R, K).to(torch.int8)
    e = emin - 1
    return RowForm(ok, q, e.to(dev), span)


def row_pass_rate(op) -> float:
    """Fraction of an MXFP4 operand's rows the int8 path takes."""
    f = row_form(op)
    return float(f.ok.float().mean()) if f.ok.numel() else 1.0


if triton is not None:  # pragma: no cover - needs CUDA
    @triton.jit
    def _mx_i8_dot(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbn, sbk, scm, scn,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # c[M, N] = a[M, K] @ b[N, K]^T, int8 operands, int32 accumulation (exact: K <= K_CHUNK)
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            a = tl.load(a_ptr + rm[:, None] * sam + kk[None, :] * sak,
                        mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
            b = tl.load(b_ptr + rn[None, :] * sbn + kk[:, None] * sbk,
                        mask=(rn[None, :] < N) & (kk[:, None] < K), other=0)
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc,
                 mask=(rm[:, None] < M) & (rn[None, :] < N))


def _int_dot_chunk(qa: torch.Tensor, qb: torch.Tensor, engine: str) -> torch.Tensor:
    """qa [M, k] int8 @ qb [N, k]^T as int32, k <= K_CHUNK."""
    if engine == "triton":
        M, k = qa.shape
        N = qb.shape[0]
        out = torch.empty((M, N), dtype=torch.int32, device=qa.device)
        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mx_i8_dot[grid](qa, qb, out, M, N, k, qa.stride(0), qa.stride(1), qb.stride(0), qb.stride(1),
                         out.stride(0), out.stride(1), BM=BM, BN=BN, BK=BK, enable_fp_fusion=False)
        return out
    return torch._int_mm(qa.contiguous(), qb.t().contiguous())


def _engine(device: torch.device, engine: str) -> str:
    if engine == "auto":
        if device.type == "cpu":
            return "torch"
        if device.type == "cuda":
            if triton is None:
                raise FormatError("the int8 row path on CUDA runs a Triton kernel and Triton is not "
                                  "installed; pass engine='torch' to use torch._int_mm")
            return "triton"
        return "torch"
    if engine not in ("torch", "triton"):
        raise FormatError(f"int8 row engine is 'auto', 'torch' or 'triton', got {engine!r}")
    if engine == "triton" and (triton is None or device.type != "cuda"):
        raise FormatError("the triton engine of the int8 row path needs Triton and a CUDA tensor")
    return engine


def int_dot(qa: torch.Tensor, qb: torch.Tensor, engine: str = "torch",
            k_chunk: int = K_CHUNK) -> torch.Tensor:
    """Exact int64 qa @ qb^T for int8 rows of at most INT_MAX in magnitude: int32 dots over K
    chunks of at most ``k_chunk`` (<= K_CHUNK) added in int64."""
    if k_chunk > K_CHUNK or k_chunk < 1:
        raise FormatError(f"k_chunk must be in [1, {K_CHUNK}], got {k_chunk}")
    K = qa.shape[1]
    out = None
    for k0 in range(0, K, k_chunk):
        part = _int_dot_chunk(qa[:, k0:k0 + k_chunk], qb[:, k0:k0 + k_chunk], engine).to(torch.int64)
        out = part if out is None else out + part
    if out is None:
        out = torch.zeros((qa.shape[0], qb.shape[0]), dtype=torch.int64, device=qa.device)
    return out


def _rows(op, idx: torch.Tensor):
    from .fp4train import Operand
    return Operand(op.rc, op.codes[idx], op.bscale[idx], op.tscale, op.src[idx], op.stochastic,
                   op.key, None if op.exp is None else op.exp[idx])


def gemm_int8_rows(a, b, out_dtype=torch.float32, engine: str = "auto", k_chunk: int = K_CHUNK,
                   stats: Optional[Dict] = None) -> torch.Tensor:
    """A B^T for two MXFP4 ``fp4train.Operand`` blocked along K, bit for bit ``fp4train.gemm``:
    outputs of two eligible rows as one int8 GEMM times a power of two, the rest by
    ``fp4train.gemm`` (module docstring). ``stats`` (a dict) receives the row and output counts
    and the engine."""
    from .fp4train import gemm
    _check_operand(a)
    _check_operand(b)
    if a.rc.block != b.rc.block or a.codes.shape[1] != b.codes.shape[1]:
        raise FormatError("int8 row path: the operands' K or block differ")
    M, K = a.codes.shape
    N = b.codes.shape[0]
    dev = a.codes.device
    eng = _engine(dev, engine)
    fa, fb = row_form(a), row_form(b)
    if K > K_TOTAL_MAX:
        fa.ok = torch.zeros_like(fa.ok)
    pa, pb = fa.ok, fb.ok
    ia, ib = pa.nonzero().flatten(), pb.nonzero().flatten()
    na, nb_ = (~pa).nonzero().flatten(), (~pb).nonzero().flatten()
    if stats is not None:
        stats.update({"rows_a": M, "rows_a_int8": int(ia.numel()), "rows_b": N,
                      "rows_b_int8": int(ib.numel()), "outputs": M * N,
                      "outputs_int8": int(ia.numel()) * int(ib.numel()), "engine": eng})
    if not (ia.numel() and ib.numel()):
        return gemm(a, b, out_dtype)                             # no output on the int8 path
    y = torch.empty((M, N), dtype=F64, device=dev)
    t = a.tscale * b.tscale
    I = int_dot(fa.q[ia], fb.q[ib], eng, k_chunk)
    acc = I.to(F64) * pow2(fa.e[ia][:, None] + fb.e[ib][None, :])
    if t != 1.0:
        acc = acc * t                                            # as fp4train.gemm, on the same value
    y[ia[:, None], ib[None, :]] = acc
    if na.numel():
        y[na] = gemm(_rows(a, na), b, F64)
    if nb_.numel():
        y[ia[:, None], nb_[None, :]] = gemm(_rows(a, ia), _rows(b, nb_), F64)
    return y.to(out_dtype)


def bits_differ(x: torch.Tensor, y: torch.Tensor) -> int:
    """Number of elements whose bits differ (NaN payloads included)."""
    if x.shape != y.shape or x.dtype != y.dtype:
        return max(x.numel(), y.numel())
    it = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
    return int((x.contiguous().view(it) != y.contiguous().view(it)).sum())
