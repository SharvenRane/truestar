"""The CUDA kernel of the `affine` weight format (`formats.py`): unsigned B bit codes u, one per byte,
with a float32 scale s and a float32 zero z per group of G inputs; the weight is (u - z) s / D.

It runs the imported layouts the INT4 kernels cannot take as they are: GPTQ 8 bit and groups other
than 32, 64 and 128, HQQ (float zero points, 1 to 8 bits, strided groups kept per weight) and
bitsandbytes LLM.int8 (`affine8:g0:d127`).

Codes are packed B bits each along a row (a little endian bit stream, formats.pack_codes): the
kernel reads the byte holding a code's low bit and the next one. Fast path: when a K tile lies inside one group (G a multiple of the tile, or one group per row) the
tile reads one scale and zero per column; with integer zero points (GPTQ, EXL2, bitsandbytes) it
multiplies the exact integer levels u - z on the tensor cores and scales the float32 partial sum
once per column and tile, the INT4 kernels' scheme. Otherwise each K tile decodes its weights in float32 as (u - z) * s', with s' = s for D = 1 and s' = s / D
correctly rounded to float32 once per weight load (on the host, cached per weight), rounds them to
the activation dtype and multiplies on the tensor cores with a float32 accumulator. A weight is
then within (u + 3 u32) |w| of the exact float64 value (u the activation dtype's unit roundoff:
the subtraction, the product and the division by D each round once in float32, then the cast), the
`wround` term of `verify.bound` for this format; the first call of every shape checks the kernel
against the float64 product of the exactly dequantized weight (verdict a), as every quantized
kernel does.

`matmul(x, qw)` is the entry point; `quantized_matmul(x, qw)` sends `affine` weights here and every
other format to `kernels.quantized_matmul`.
"""

from __future__ import annotations

from typing import Optional

import torch

from . import formats as F
from . import kernels as Q

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None
    tl = None

# injected bugs (tests only): a kernel the verdict (a) check must refuse
BUGS = {"zero_group": 1, "scale_row": 2, "no_div": 3}


def _tiles(M: int):
    if M <= 16:
        return 16, 64, 64, 4, 3
    if M <= 64:
        return 32, 64, 64, 4, 3
    return 64, 64, 64, 4, 3


if triton is not None:

    @triton.jit
    def _affine_kernel(x_ptr, u_ptr, s_ptr, z_ptr, y_ptr, M, N, K, NG, G, W, sxm, sxk, sun, sym, syn,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, B: tl.constexpr,
                       BUG: tl.constexpr, GROUPED: tl.constexpr, INTZ: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        mm = rm[:, None] < M
        nm = rn[None, :] < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            km = kk < K
            a = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :] * sxk, mask=mm & km[None, :], other=0.0)
            wm = km[:, None] & nm
            if B == 8:
                u = tl.load(u_ptr + rn[None, :] * sun + kk[:, None], mask=wm, other=0).to(tl.float32)
            else:
                # code k of a row at bit k B of its byte stream: the byte holding its low bit and the
                # next one (a code may cross into it), shifted down and masked
                o = kk * B
                byte = o >> 3
                sh = (o & 7).to(tl.int32)
                lo = tl.load(u_ptr + rn[None, :] * sun + byte[:, None], mask=wm, other=0).to(tl.int32)
                hi = tl.load(u_ptr + rn[None, :] * sun + byte[:, None] + 1,
                             mask=wm & (byte[:, None] + 1 < W), other=0).to(tl.int32)
                u = (((hi << 8) | lo) >> sh[:, None]) & ((1 << B) - 1)
                u = u.to(tl.float32)
            sn = rn
            if BUG == 2:
                sn = tl.minimum(rn + 1, N - 1)
            if GROUPED:
                # a K tile lies inside one group: one scale and one zero per column for the whole tile
                gt = k0 // G
                if BUG == 1:
                    gt = tl.minimum(gt + 1, NG - 1)
                zt = tl.load(z_ptr + rn * NG + gt, mask=rn < N, other=0.0)
                st = tl.load(s_ptr + sn * NG + gt, mask=rn < N, other=0.0)
                if INTZ:
                    # integer zero points: u - z is an integer of at most 255 in magnitude, exact in
                    # float16 and bfloat16, so the tile's dot product is of the exact codes and the
                    # scale multiplies the float32 partial sum once per column (no per weight rounding)
                    part = tl.dot(a, (u - zt[None, :]).to(a.dtype), input_precision="ieee")  # exact integer levels
                    acc += part * st[None, :]
                else:
                    w = (u - zt[None, :]) * st[None, :]
                    acc = tl.dot(a, w.to(a.dtype), acc, input_precision="ieee")
            else:
                g = kk // G
                if BUG == 1:
                    g = tl.minimum(g + 1, NG - 1)
                gi = rn[None, :] * NG + g[:, None]
                z = tl.load(z_ptr + gi, mask=wm, other=0.0)
                s = tl.load(s_ptr + sn[None, :] * NG + g[:, None], mask=wm, other=0.0)
                w = (u - z) * s
                acc = tl.dot(a, w.to(a.dtype), acc, input_precision="ieee")
        tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, acc.to(y_ptr.dtype.element_ty), mask=mm & nm)


def _integer_zeros(qw: F.QuantWeight) -> bool:
    """Every zero point an integer in [0, 255] (GPTQ, EXL2, bitsandbytes; not HQQ's float zeros),
    cached on the weight."""
    key = qw.zero.data_ptr()
    got = getattr(qw, "_affine_intz", None)
    if got is None or got[0] != key:
        z = qw.zero
        got = (key, bool(torch.equal(z, torch.round(z)) and bool(((z >= 0) & (z <= 255)).all())))
        qw._affine_intz = got
    return got[1]


def _kernel_scale(qw: F.QuantWeight, inject: Optional[str]) -> torch.Tensor:
    """s / D correctly rounded to float32 (s itself for D = 1), cached on the weight."""
    d = qw.fmt.div
    if d == 1 or inject == "no_div":
        return qw.scale
    key = (qw.scale.data_ptr(), d)
    got = getattr(qw, "_affine_ks", None)
    if got is None or got[0] != key:
        got = (key, F.div_f32_rn(qw.scale, float(d)).contiguous())
        qw._affine_ks = got
    return got[1]


def matmul(x: torch.Tensor, qw: F.QuantWeight, inject: Optional[str] = None) -> torch.Tensor:
    """y = x @ dequant(W)^T for an `affine` weight; x float16 or bfloat16 [M, K] on CUDA."""
    N, K = qw.shape
    if qw.fmt.kind != "affine":
        raise Q.QuantKernelError(f"affine matmul: got a {qw.fmt.spec} weight")
    Q._check_x(x, K, "affine matmul")
    if inject is not None and inject not in BUGS:
        raise ValueError(f"[TS2213] unknown injected bug {inject!r} for affine; known: {sorted(BUGS)}")
    if qw.perm is not None:
        x = x[:, qw.perm.to(x.device)].contiguous()      # kernel input k = model input perm[k]
    G = qw.fmt.group or K
    NG = K // G
    B = qw.fmt.bits
    W = K * B // 8
    if qw.data.dtype != torch.uint8 or tuple(qw.data.shape) != (N, W) or (K * B) % 8:
        raise Q.QuantKernelError(f"{qw.fmt.spec}: codes must be packed uint8 [{N}, {W}]")
    if tuple(qw.scale.shape) != (N, NG) or qw.zero is None or tuple(qw.zero.shape) != (N, NG):
        raise Q.QuantKernelError(f"{qw.fmt.spec}: scale and zero must be float32 [{N}, {NG}]")
    s = _kernel_scale(qw, inject).to(torch.float32).contiguous()
    z = qw.zero.to(torch.float32).contiguous()
    M = x.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, BK, nw, ns = _tiles(M)
    if NG > 1 and G % 16 == 0:
        BK = min(BK, G)                      # a tile never crosses a group
    grouped = NG == 1 or G % BK == 0
    intz = grouped and _integer_zeros(qw)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    bug = BUGS.get(inject, 0) if inject != "no_div" else 0
    _affine_kernel[grid](x, qw.data, s, z, y, M, N, K, NG, G, W, x.stride(0), x.stride(1),
                         qw.data.stride(0), y.stride(0), y.stride(1), BM=BM, BN=BN, BK=BK, B=B, BUG=bug,
                         GROUPED=grouped, INTZ=intz,
                         num_warps=nw, num_stages=ns, enable_fp_fusion=False)
    return y


def quantized_matmul(x: torch.Tensor, qw: F.QuantWeight, inject: Optional[str] = None,
                     return_act: bool = False):
    """`kernels.quantized_matmul` for every format, `matmul` for `affine` weights."""
    if qw.fmt.kind == "affine":
        y = matmul(x, qw, inject)
        return (y, None) if return_act else y
    return Q.quantized_matmul(x, qw, inject=inject, return_act=return_act)
