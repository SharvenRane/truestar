"""Quantized matmul kernels (Triton, CUDA): y[M, N] = x[M, K] @ W[N, K]^T.

* `w8`: weight only INT8, per channel float32 scale. INT8 widens exactly to the activation dtype,
  `tl.dot` accumulates in float32, the scale multiplies the accumulator once per output.
* `w4`: weight only INT4, per group float16 scale. One loop step per group: the low nibbles are
  the group's first half and the high nibbles its second (see `formats.QuantWeight`), so two
  `tl.dot` calls need no interleave; the group's exact integer dot product (float32) is scaled
  once and added. The weight is never rounded to float16 times scale, which is what kernels that
  dequantize before the dot do (an extra rounding per weight that the format does not have).
* `fp8`: W8A8 with `tl.dot` on float8 operands (native `mma ... e4m3` / `e5m2` on sm_89 and up,
  checked in scripts/probe_quant_triton.py), float32 accumulate, per token activation scale times
  per channel or per tensor weight scale in the epilogue.
* `fp4`: W4A4 NVFP4 (E4M3 block 16 plus tensor scale) and MXFP4 (E8M0 block 32) with
  `tl.dot_scaled` (native `mma ... kind::mxf4nvf4.block_scale` on sm_120).
* `quant_act_fp8`, `quant_act_fp4`: the run time activation quantizers, one program per row (FP8)
  or per row and 128 inputs (FP4).
* `w4` with a zero point (`int4:gG:zp`, the GPTQ and AWQ layout): the unsigned nibble u and the
  group's zero z both become 1024 + u and 1024 + z in float16 by the same mantissa trick, and
  their difference u - z is exact; the rest is the symmetric kernel. A GPTQ act order
  permutation is applied to the activations (one gather) before the kernel.
* `i8`: W8A8 INT8 (`int8_dyn`) with `tl.dot` on int8 operands (`mma ... s8.s8.s32`), exact int32
  accumulation, per token activation scale times per channel weight scale in the epilogue;
  `quant_act_i8` is its per token quantizer (round half to even of x / (amax / 127)).
* `fp8b`: FP8 E4M3 with 128 x 128 weight blocks and per token, per 128 input activation scales
  (`fp8_e4m3:b128`, the layout of block scaled FP8 checkpoints): each 128 wide K step is one
  float32 `tl.dot`, times its activation scale, added by one fused multiply add with its weight
  scale (`acc = fma(dot * sa, sb, acc)`); `quant_act_fp8_groups` is its quantizer.

Tile shapes are fixed per M bucket (no autotuning, no split K). `inject=` compiles a deliberately
wrong variant of a kernel (a `BUG` constexpr) so tests can show that verification names the
kernel bug and keeps it apart from the format's own loss. It is never set by Truestar itself.
"""

from __future__ import annotations

import re
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except Exception:  # pragma: no cover
    triton = None
    tl = None

from .formats import FormatError, QuantAct, QuantWeight, parse

# Bugs a test can inject, per kernel. Keys are names used in the docs and tests.
BUGS = {
    "w8": {"channel_scale_shift": 1},
    "w4": {"group_scale_shift": 1, "group_boundary_half": 2, "nibble_swap": 3,
           "last_group_scale": 4, "zero_next_group": 5, "zero_off_by_one": 6},
    "i8": {"channel_scale_shift": 1, "scale_bf16": 2, "act_truncate": 3},
    "nf4": {"block_scale_shift": 1, "level_off_by_one": 2},
    "fp8b": {"weight_block_row_shift": 1, "act_group_shift": 2},
    "fp8": {"tensor_scale_for_channel": 1, "fp16_accumulate": 4},
    "fp4": {"block_scale_shift": 1, "block32_for_nvfp4": 2, "nibble_swap": 3},
}


class QuantKernelError(RuntimeError):
    """A quantized kernel cannot run here (no CUDA, no Triton, a shape it does not support), TS2213 or
    the code the message names. Raised, never answered by a quiet fallback to another path."""

    def __init__(self, *args):
        super().__init__(*args)
        named = re.search(r"\[(TS\d{3,4})\]", str(args[0]) if args else "")
        self.code = named.group(1) if named else "TS2213"


def available() -> bool:
    """True when Triton is installed and a CUDA GPU is visible."""
    return triton is not None and torch.cuda.is_available()


def _need_cuda(t: torch.Tensor, what: str) -> None:
    if triton is None:
        raise QuantKernelError("quantized kernels need Triton, which is not installed")
    if t.device.type != "cuda":
        raise QuantKernelError(f"{what}: quantized kernels run on CUDA only, got a {t.device.type} "
                               "tensor (no CPU fallback)")


# test hook (tests/test_fp8_cast_route.py): the quantizers cast to float16 before float8, the route
# Triton 3.7 takes below sm_90, so that route's codes are checked on any GPU
_CAST_VIA_F16 = False
FP8_MIN_CC = (8, 9)     # Triton's float8 E4M3 type and float8 dots (Kaggle T4 suite: fp8e4nv refused on sm_75)
# tl.dot_scaled on e2m1 with NVFP4's float8 e4m3 block scales: on sm_89 Triton 3.6 aborts in its
# TritonGPUAccelerateMatmul pass (DenseElementsAttr assertion, L40S 12-06), a compiler crash in place
# of a result; MXFP4 (e8m0 scales) compiles and passes there. Native on sm_120.
# sm_90 (H100, 12-09, Triton 3.6) aborts in the same pass with the same assertion, with Truestar's
# mma.sync rule (hopper_mma) and with TRUESTAR_HOPPER_WGMMA=1 alike: refused there too, so NVFP4 is
# an sm_100 and newer format (block scaled MMA in the instruction set).
NVFP4_MIN_CC = (10, 0)
# Every float8 tl.dot here says max_num_imprecise_acc=0. Without it Triton's NVIDIA backend takes
# 2**30 on sm_90 alone (max_num_imprecise_acc_default), and wgmma then sums the whole K loop in its
# reduced precision float8 accumulator: the result misses the float32 accumulation error bound by
# 3 to 6 times on an H100. With 0 (Triton 3.6 and 3.9, compiled offline for sm_90) the dot leaves
# wgmma: float8 widens exactly to float16 and mma.sync m16n8k16 accumulates in float32, the
# float32 accumulation the bound assumes (a value of 32 to 128 would keep wgmma and add each
# wgmma result to a float32 sum, but a 32 term float8 partial would still be reduced precision).
# Other targets already take 0: their PTX is byte identical with and without it
# (tests/test_quant_sm90.py checks the argument on every float8 dot).
# sm_89 is the exception: Triton lowers a float8 dot there to Ada's native mma.sync e4m3, whose
# float32 accumulator is reduced precision as well (L40S, 12-06: 10x the float32 accumulation bound at
# K 512, 1.5x at K 4096, so every FP8 first call check refused the kernel, TS664 / TS460). On sm_89 the
# operands widen to float16 first (exact for e4m3 and e5m2) and the dot is a float16 one with a true
# float32 accumulator (1e-4 of the bound). _widen8 gives the kernels' WIDEN argument.
# Decision D6 (quant/fp8units.py) states the rule behind both: a 13 bit FP8 unit is never used, and a
# GPU whose FP8 unit has no probe record widens as sm_89 does.


def _widen8(t: torch.Tensor) -> bool:
    """True where the FP8 unit is not admitted and Triton would reach it (sm_89, or a GPU no probe
    record covers): the operands widen exactly to float16 first (quant/fp8units.py, route widen_f16)."""
    from .fp8units import WIDEN_F16, kernel_route

    return kernel_route(t.device) == WIDEN_F16


def _need_cc(t: torch.Tensor, what: str, cc=FP8_MIN_CC) -> None:
    """Refuse (TS1890) a kernel whose instructions this GPU does not have, before Triton compiles it."""
    got = tuple(torch.cuda.get_device_capability(t.device))
    if got < tuple(cc):
        raise QuantKernelError(f"[TS1890] {what}: needs an NVIDIA GPU of sm_{cc[0]}{cc[1]} or newer; this "
                               f"GPU is sm_{got[0]}{got[1]} (no other format is run in its place)")


def _bug(kind: str, inject: Optional[str]) -> int:
    if inject is None:
        return 0
    if inject not in BUGS[kind]:
        raise ValueError(f"[TS2213] unknown injected bug {inject!r} for {kind}; known: {sorted(BUGS[kind])}")
    return BUGS[kind][inject]


# int4 at M >= W4_BIG_M (0.64 to 0.71x of cuBLAS, the zero point layout included):
# the dequantization of a weight tile (nibble split, mantissa trick, zero point) is paid once per
# BM rows, so 128 row tiles halve it per output. Candidates only: each sums every group's two dots
# in the same K order as the 64 x 128 tile (same bits, tests/test_quant_tiles.py), and none is the
# default until the locked pass has timed them; W4_BIG None
# keeps the 64 x 128 tile. Two stages: three stages of a 128 x 128 tile at group 128 need 120 KB of
# shared memory, above the 99 KB of an sm_120 block.
W4_BIG_M = 256
# Only the spill free tile of the four surveyed with ptxas through Triton (2026-12-01, sm_120, group
# 128): 128 x 64 with 8 warps, 216 registers (244 with the zero point); 128 x 128 at 8 warps spilled
# 54 to 120 bytes, 128 x 64 and 128 x 128 at 4 warps 30 to 240 bytes (tests/test_quant_tiles.py).
W4_BIG_CANDIDATES = ((128, 64, 0, 8, 2),)
W4_BIG = None


def _tiles(M: int, kind: str, cc=None):
    """Fixed tile shapes per M bucket: (BM, BN, BK, warps, stages). Chosen from a sweep on an RTX
    5070 Ti over the Llama 7B class shapes of scripts/bench_quant.py (docs/QUANT.md).

    cc is the device capability. On (9, 0) a 64 row w8 tile lowers to wgmma and the 16 and 32
    row tiles to mma.sync, whose float32 sums round differently, so a row's bits would depend on
    the batch size; there every w8 bucket above 16 rows keeps the 32 row tile (mma.sync)."""
    if kind == "fp4":
        if M <= 16:
            return 16, 64, 128, 4, 3
        if M <= 64:
            return 64, 64, 128, 4, 3
        return 128, 128, 128, 8, 3
    if kind == "w4":                      # BK is the group
        if M >= W4_BIG_M and W4_BIG is not None:
            return W4_BIG
        if M <= 16:
            return 16, 32, 0, 4, 4
        if M <= 64:
            return 32, 64, 0, 4, 3
        return 64, 128, 0, 4, 3
    if kind == "w8":
        if M <= 16:
            return 16, 32, 128, 4, 4
        if M <= 64 or tuple(cc or ()) == (9, 0):
            return 32, 64, 128, 4, 3
        return 64, 64, 128, 4, 3
    if M <= 16:                           # fp8
        return 16, 32, 128, 4, 4
    if M <= 64:
        return 64, 64, 128, 4, 3
    return 128, 128, 128, 8, 3


if triton is not None:

    @triton.jit
    def _w8_kernel(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K, sxm, sxk, swn, swk, sym, syn,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BUG: tl.constexpr,
                   BF16: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            a = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :] * sxk,
                        mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
            b = tl.load(w_ptr + rn[None, :] * swn + kk[:, None] * swk,
                        mask=(rn[None, :] < N) & (kk[:, None] < K), other=0)
            if BF16:
                bw = b.to(a.dtype)
            else:
                # exact INT8 to float16: q + 128 in the mantissa of 1024, minus 1152
                u = (b.to(tl.int16, bitcast=False) + 128) | 0x6400
                bw = u.to(tl.float16, bitcast=True) - 1152.0
            acc = tl.dot(a, bw, acc, input_precision="ieee")  # pinned: never TF32, whatever reaches it
        sn = rn
        if BUG == 1:
            sn = tl.minimum(rn + 1, N - 1)
        s = tl.load(s_ptr + sn, mask=rn < N, other=0.0)
        out = acc * s[None, :]
        tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, out.to(y_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def _w4_kernel(x_ptr, w_ptr, s_ptr, z_ptr, y_ptr, M, N, K, NG, sxm, sxk, swn, sym, syn,
                   BM: tl.constexpr, BN: tl.constexpr, G: tl.constexpr, BUG: tl.constexpr,
                   BF16: tl.constexpr, ZP: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rj = tl.arange(0, G // 2)
        mm = rm[:, None] < M
        nm = rn[None, :] < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(0, NG):
            k0 = g * G
            xl = tl.load(x_ptr + rm[:, None] * sxm + (k0 + rj[None, :]) * sxk, mask=mm, other=0.0)
            xh = tl.load(x_ptr + rm[:, None] * sxm + (k0 + G // 2 + rj[None, :]) * sxk, mask=mm,
                         other=0.0)
            b = tl.load(w_ptr + rn[None, :] * swn + (g * (G // 2) + rj[:, None]), mask=nm,
                        other=0).to(tl.int16)
            if ZP:
                lo = b & 15                # unsigned codes u in 0..15
                hi = (b >> 4) & 15
            else:
                lo = (b & 15) ^ 8          # offset binary: q + 8 in 0..15
                hi = ((b >> 4) & 15) ^ 8
            if BUG == 3:
                lo, hi = hi, lo
            # exact INT4 to float without an integer to float conversion: put q + 8 in the low
            # mantissa bits of 1024 (float16) or 128 (bfloat16), then subtract 1032 or 136
            if ZP:
                # the zero point the same way: (1024 + u) - (1024 + z) = u - z exactly
                zg = g
                if BUG == 5:
                    zg = (g + 1) % NG
                z = tl.load(z_ptr + rn * NG + zg, mask=rn < N, other=0).to(tl.int16)
                if BUG == 6:
                    z = tl.maximum(z - 1, 0).to(tl.int16)   # a GPTQ v1 zero read without its + 1
                if BF16:
                    zf = (z | 0x4300).to(tl.bfloat16, bitcast=True)
                    lo = (lo | 0x4300).to(tl.bfloat16, bitcast=True) - zf[None, :]
                    hi = (hi | 0x4300).to(tl.bfloat16, bitcast=True) - zf[None, :]
                else:
                    zf = (z | 0x6400).to(tl.float16, bitcast=True)
                    lo = (lo | 0x6400).to(tl.float16, bitcast=True) - zf[None, :]
                    hi = (hi | 0x6400).to(tl.float16, bitcast=True) - zf[None, :]
            elif BF16:
                lo = (lo | 0x4300).to(tl.bfloat16, bitcast=True) - 136.0
                hi = (hi | 0x4300).to(tl.bfloat16, bitcast=True) - 136.0
            else:
                lo = (lo | 0x6400).to(tl.float16, bitcast=True) - 1032.0
                hi = (hi | 0x6400).to(tl.float16, bitcast=True) - 1032.0
            if BUG == 2:
                # the kernel believes the groups hold G / 2 inputs: two scales per real group,
                # read at the wrong flat positions
                il = rn * NG + 2 * g
                sl = tl.load(s_ptr + il, mask=(rn < N) & (il < N * NG), other=0.0).to(tl.float32)
                sh = tl.load(s_ptr + il + 1, mask=(rn < N) & (il + 1 < N * NG),
                             other=0.0).to(tl.float32)
                acc += (tl.dot(xl, lo, input_precision="ieee") * sl[None, :]
                        + tl.dot(xh, hi, input_precision="ieee") * sh[None, :])  # pinned IEEE
            else:
                gi = g
                if BUG == 1:
                    gi = (g + 1) % NG
                if BUG == 4:
                    # an off by one at the last group boundary: it reuses the previous scale
                    gi = tl.where(g == NG - 1, g - 1, g)
                s = tl.load(s_ptr + rn * NG + gi, mask=rn < N, other=0.0).to(tl.float32)
                part = tl.dot(xh, hi, tl.dot(xl, lo, input_precision="ieee"), input_precision="ieee")  # pinned IEEE
                acc += part * s[None, :]
        tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, acc.to(y_ptr.dtype.element_ty),
                 mask=mm & nm)

    @triton.jit
    def _fp8_kernel(x_ptr, sx_ptr, w_ptr, sw_ptr, y_ptr, M, N, K, sxm, sxk, swn, swk, sym, syn,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    SW_CHANNEL: tl.constexpr, BUG: tl.constexpr, WIDEN: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        if BUG == 4:
            acc16 = tl.zeros((BM, BN), dtype=tl.float16)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            a = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :] * sxk,
                        mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
            b = tl.load(w_ptr + rn[None, :] * swn + kk[:, None] * swk,
                        mask=(rn[None, :] < N) & (kk[:, None] < K), other=0.0)
            if WIDEN:       # sm_89: exact float16 operands, a float32 accumulator (see _widen8)
                a = a.to(tl.float16)
                b = b.to(tl.float16)
            if BUG == 4:
                acc16 = tl.dot(a, b, acc16, out_dtype=tl.float16, max_num_imprecise_acc=0)
            else:
                acc = tl.dot(a, b, acc, max_num_imprecise_acc=0)  # tf32-guard: float8 operands
        if BUG == 4:
            acc = acc16.to(tl.float32)
        sx = tl.load(sx_ptr + rm, mask=rm < M, other=0.0)
        if SW_CHANNEL:
            if BUG == 1:
                sw = tl.load(sw_ptr + rn * 0, mask=rn < N, other=0.0)
            else:
                sw = tl.load(sw_ptr + rn, mask=rn < N, other=0.0)
        else:
            sw = tl.load(sw_ptr + rn * 0, mask=rn < N, other=0.0)
        out = acc * sx[:, None] * sw[None, :]
        tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, out.to(y_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def _i8_kernel(x_ptr, sx_ptr, w_ptr, sw_ptr, y_ptr, M, N, K, sxm, sxk, swn, swk, sym, syn,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BUG: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            a = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :] * sxk,
                        mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
            b = tl.load(w_ptr + rn[None, :] * swn + kk[:, None] * swk,
                        mask=(rn[None, :] < N) & (kk[:, None] < K), other=0)
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)   # exact: check_i8_accumulator proved |acc| < 2^31
        sx = tl.load(sx_ptr + rm, mask=rm < M, other=0.0)
        if BUG == 2:
            sx = sx.to(tl.bfloat16).to(tl.float32)
        sn = rn
        if BUG == 1:
            sn = tl.minimum(rn + 1, N - 1)
        sw = tl.load(sw_ptr + sn, mask=rn < N, other=0.0)
        out = acc.to(tl.float32) * sx[:, None] * sw[None, :]
        tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, out.to(y_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def _quant_i8_rows(x_ptr, q_ptr, s_ptr, K, sxm, sxk, BLOCK: tl.constexpr,
                       BUG: tl.constexpr):
        row = tl.program_id(0)
        r = tl.arange(0, BLOCK)
        am = tl.zeros((BLOCK,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK):
            v = tl.load(x_ptr + row * sxm + (k0 + r) * sxk, mask=k0 + r < K, other=0.0)
            am = tl.maximum(am, tl.abs(v.to(tl.float32)))
        amax = tl.max(am, axis=0)
        s = tl.math.div_rn(amax, 127.0)
        tl.store(s_ptr + row, s)
        d = tl.where(s > 0, s, 1.0)
        for k0 in range(0, K, BLOCK):
            v = tl.load(x_ptr + row * sxm + (k0 + r) * sxk, mask=k0 + r < K, other=0.0)
            # round to odd keeps a sticky bit, so the integer rounding below is one correct
            # rounding (half to even) of the exact quotient
            q = _div_odd(v.to(tl.float32), d)
            if BUG == 3:
                q = libdevice.trunc(q)
            else:
                q = libdevice.rint(q)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0)
            tl.store(q_ptr + row * K + k0 + r, q.to(tl.int8), mask=k0 + r < K)

    @triton.jit
    def _fp8b_kernel(x_ptr, sx_ptr, w_ptr, sw_ptr, y_ptr, M, N, K, KB, sxm, sxk, swn, swk,
                     sym, syn, BM: tl.constexpr, BN: tl.constexpr, B: tl.constexpr,
                     BUG: tl.constexpr, ONE_BLOCK: tl.constexpr, WIDEN: tl.constexpr):
        # x fp8 [M, K], sx float32 [M, KB]; w fp8 [N, K], sw float32 [ceil(N / B), KB]; KB = K / B
        # Per K step: part = the step's float32 dot, then acc = fma(part * sa, sb, acc): a multiply
        # and a fused multiply add per output instead of two multiplies and an add.
        # sa * sb is never formed on its own: two tiny scales give a subnormal or zero product even
        # where part * sa * sb is a normal number, and the step lost that precision (
        # a first form fma(part, sa * sb, acc)). ONE_BLOCK: BN divides B, so a tile's columns all
        # lie in one weight block and sb is one scalar.
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, B)
        nb = rn // B
        nb0 = (pid_n * BN) // B
        if BUG == 1:
            nb = tl.minimum(nb + 1, (N - 1) // B)
            nb0 = tl.minimum(nb0 + 1, (N - 1) // B)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(0, KB):
            kk = kb * B + rk
            a = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :] * sxk,
                        mask=rm[:, None] < M, other=0.0)
            b = tl.load(w_ptr + rn[None, :] * swn + kk[:, None] * swk,
                        mask=rn[None, :] < N, other=0.0)
            ka = kb
            if BUG == 2:
                ka = (kb + 1) % KB
            sa = tl.load(sx_ptr + rm * KB + ka, mask=rm < M, other=0.0)
            if WIDEN:       # sm_89: exact float16 operands, a float32 accumulator (see _widen8)
                a = a.to(tl.float16)
                b = b.to(tl.float16)
            part = tl.dot(a, b, max_num_imprecise_acc=0)  # tf32-guard: float8 operands
            pa = part * sa[:, None]
            if ONE_BLOCK:
                acc = tl.fma(pa, tl.load(sw_ptr + nb0 * KB + kb), acc)
            else:
                sb = tl.load(sw_ptr + nb * KB + kb, mask=rn < N, other=0.0)
                acc = tl.fma(pa, sb[None, :], acc)
        tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, acc.to(y_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def _quant_fp8_groups(x_ptr, q_ptr, s_ptr, K, KB, sxm, sxk, FMAX: tl.constexpr,
                          B: tl.constexpr, VIA16: tl.constexpr = False):
        row = tl.program_id(0)
        kb = tl.program_id(1)
        r = kb * B + tl.arange(0, B)
        v = tl.load(x_ptr + row * sxm + r * sxk).to(tl.float32)
        amax = tl.max(tl.abs(v), axis=0)
        s = tl.math.div_rn(amax, FMAX)
        tl.store(s_ptr + row * KB + kb, s)
        q = _div_odd(v, tl.where(s > 0, s, 1.0))
        q = _fp8_clamp_grid(q, FMAX)
        if VIA16:
            q = q.to(tl.float16)
        tl.store(q_ptr + row * K + r, q.to(q_ptr.dtype.element_ty))

    @triton.jit
    def _fp4_kernel(x_ptr, sx_ptr, w_ptr, sw_ptr, tsx_ptr, tsw_ptr, y_ptr, M, N, K, KS, sym, syn,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr,
                    FMT_NV: tl.constexpr, BUG: tl.constexpr):
        # x: uint8 [M, K/2]; sx: [M, K/G]; w: uint8 [N, K/2]; sw: [N, K/G]; KS = K / G
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rkp = tl.arange(0, BK // 2)
        rs = tl.arange(0, BK // G)
        mm = rm[:, None] < M
        nm = rn[:, None] < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            a = tl.load(x_ptr + rm[:, None] * (K // 2) + (k0 // 2 + rkp[None, :]), mask=mm, other=0)
            b = tl.load(w_ptr + rn[None, :] * (K // 2) + (k0 // 2 + rkp[:, None]),
                        mask=rn[None, :] < N, other=0)
            if BUG == 3:
                b = ((b >> 4) | (b << 4)).to(tl.uint8)
            sa = tl.load(sx_ptr + rm[:, None] * KS + (k0 // G + rs[None, :]), mask=mm)
            si = k0 // G + rs[None, :]
            if BUG == 1:
                si = tl.minimum(si + 1, KS - 1)
            if BUG == 2:
                # an NVFP4 tensor read as if its scales covered 32 inputs each
                flat = rn[:, None] * (K // 32) + (k0 + rs[None, :] * G) // 32
                sb = tl.load(sw_ptr + flat, mask=nm)
            else:
                sb = tl.load(sw_ptr + rn[:, None] * KS + si, mask=nm)
            acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
        if FMT_NV:
            acc = acc * (tl.load(tsx_ptr) * tl.load(tsw_ptr))
        tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, acc.to(y_ptr.dtype.element_ty),
                 mask=mm & (rn[None, :] < N))

    @triton.jit
    def _div_odd(x, d):
        # x / d rounded to odd: truncate, then set the last bit when the division was inexact.
        # A second rounding to a format with at least two fewer bits then equals one correct
        # rounding of the exact quotient (no double rounding at the format's midpoints).
        q = libdevice.div_rz(x, d)
        r = libdevice.fma(-q, d, x)
        bits = q.to(tl.int32, bitcast=True) | (r != 0).to(tl.int32)
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _fp8_clamp_grid(q, FMAX: tl.constexpr):
        # saturate at +-FMAX, then _fp8_grid; a NaN stays NaN (tl.minimum and tl.maximum return
        # the other operand for a NaN, so a NaN input became the code of -FMAX or FMAX: review
        # 12-04), and the cast writes the format's NaN code
        c = tl.minimum(tl.maximum(q, -FMAX), FMAX)
        return _fp8_grid(tl.where(q != q, q, c), FMAX)

    @triton.jit
    def _fp8_grid(q, FMAX: tl.constexpr):
        # q (float32, already clamped to +-FMAX) rounded to nearest even onto the E4M3 grid
        # (FMAX 448: 3 mantissa bits, smallest normal exponent -6) or the E5M2 grid (FMAX 57344:
        # 2 bits, -14), still a float32. The cast to float8 after it is then exact on every
        # GPU. Triton 3.7 casts float32 to float8 through float16 below sm_90 (a first rounding to
        # float16, then one to float8: wrong codes next to the float8 midpoints, AWS L40S 12-03);
        # the cast is direct from sm_90. Every float8 value is a float16 value, so the route no
        # longer matters. The scaling by a power of two is exact; (y + 2^23) - 2^23 is the round
        # to nearest even of 0 <= y < 2^22; q's sign bit is kept (a negative zero stays one).
        qb = q.to(tl.int32, bitcast=True)
        e = ((qb >> 23) & 0xFF) - 127
        if FMAX == 448.0:
            qe = tl.maximum(e, -6) - 3                    # exponent of one step of the grid at |q|
        else:
            qe = tl.maximum(e, -14) - 2
        step = ((qe + 127) << 23).to(tl.float32, bitcast=True)
        inv = ((127 - qe) << 23).to(tl.float32, bitcast=True)
        y = tl.abs(q) * inv
        r = (y + 8388608.0) - 8388608.0
        g = (r * step).to(tl.int32, bitcast=True) | ((qb >> 31) << 31)
        return g.to(tl.float32, bitcast=True)

    @triton.jit
    def _quant_fp8_rows(x_ptr, q_ptr, s_ptr, K, sxm, sxk, FMAX: tl.constexpr,
                        BLOCK: tl.constexpr, VIA16: tl.constexpr = False):
        row = tl.program_id(0)
        r = tl.arange(0, BLOCK)
        am = tl.zeros((BLOCK,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK):
            v = tl.load(x_ptr + row * sxm + (k0 + r) * sxk, mask=k0 + r < K, other=0.0)
            am = tl.maximum(am, tl.abs(v.to(tl.float32)))
        amax = tl.max(am, axis=0)
        s = tl.math.div_rn(amax, FMAX)
        tl.store(s_ptr + row, s)
        d = tl.where(s > 0, s, 1.0)
        for k0 in range(0, K, BLOCK):
            v = tl.load(x_ptr + row * sxm + (k0 + r) * sxk, mask=k0 + r < K, other=0.0)
            q = _div_odd(v.to(tl.float32), d)
            q = _fp8_clamp_grid(q, FMAX)
            if VIA16:
                q = q.to(tl.float16)
            tl.store(q_ptr + row * K + k0 + r, q.to(q_ptr.dtype.element_ty), mask=k0 + r < K)

    @triton.jit
    def _e2m1_code(v, u):
        # E2M1 code of v / u, round to nearest even, saturating at 6, by comparing |v| with the
        # rounding midpoints times u. u has at most 4 significant bits (an E4M3 or E8M0 scale)
        # and every midpoint at most 3, so each product is exact; v is the exact value or its
        # round to odd, which compares with an exact short threshold as the exact value does.
        a = tl.abs(v)
        c = ((a > 0.25 * u).to(tl.int32) + (a >= 0.75 * u).to(tl.int32)
             + (a > 1.25 * u).to(tl.int32) + (a >= 1.75 * u).to(tl.int32)
             + (a > 2.5 * u).to(tl.int32) + (a >= 3.5 * u).to(tl.int32)
             + (a > 5.0 * u).to(tl.int32))
        c = tl.where(u > 0, c, 0)
        return tl.where((v < 0) & (c != 0), c + 8, c)

    @triton.jit
    def _quant_fp4_rows(x_ptr, q_ptr, s_ptr, am_ptr, ts_ptr, K, sxm, sxk,
                        G: tl.constexpr, NB: tl.constexpr, FMT_NV: tl.constexpr):
        # one program per (row, NB blocks of G inputs)
        row = tl.program_id(0)
        cb = tl.program_id(1)
        rb = tl.arange(0, NB)
        rg = tl.arange(0, G)
        k = cb * NB * G + rb[:, None] * G + rg[None, :]
        km = k < K
        v = tl.load(x_ptr + row * sxm + k * sxk, mask=km, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(v), axis=1)                                   # [NB]
        bi = cb * NB + rb
        bm = bi * G < K
        if FMT_NV:
            # tensor scale amax / (448 * 6), correctly rounded (each program computes the same)
            ts = tl.math.div_rn(tl.load(am_ptr), 2688.0)
            if (row == 0) & (cb == 0):
                tl.store(ts_ptr, ts)
            bs = tl.math.div_rn(tl.math.div_rn(amax, 6.0), tl.where(ts > 0, ts, 1.0))
            bs8 = _fp8_clamp_grid(bs, 448.0).to(tl.float8e4nv)
            tl.store(s_ptr + row * (K // G) + bi, bs8, mask=bm)
            y = _div_odd(v, tl.where(ts > 0, ts, 1.0))
            u = tl.where(ts > 0, bs8.to(tl.float32), 0.0)
            c = _e2m1_code(y, u[:, None])                                  # [NB, G]
        else:
            bits = amax.to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 255) - 127
            e = tl.where(amax > 0, e, -127) - 2
            e = tl.minimum(tl.maximum(e, -127), 127)
            tl.store(s_ptr + row * (K // G) + bi, (e + 127).to(tl.uint8), mask=bm)
            inv = ((127 - tl.minimum(tl.maximum(e, -126), 127)) << 23).to(tl.float32, bitcast=True)
            c = _e2m1_code(v * inv[:, None], 1.0)                         # [NB, G]
        pairs = tl.reshape(c, (NB * G // 2, 2))
        lo, hi = tl.split(pairs)
        byte = (lo | (hi << 4)).to(tl.uint8)
        o = cb * (NB * G // 2) + tl.arange(0, NB * G // 2)
        tl.store(q_ptr + row * (K // 2) + o, byte, mask=o < K // 2)


    @triton.jit
    def _nf4_kernel(x_ptr, w_ptr, s_ptr, t_ptr, y_ptr, M, N, K, NG, sxm, sxk, swn, sym, syn,
                    BM: tl.constexpr, BN: tl.constexpr, G: tl.constexpr, BUG: tl.constexpr):
        # NF4 weight only: per block of G inputs, the codes' float32 levels times the block's
        # float32 absmax (one float32 rounding), rounded once to the activation dtype, then one
        # float32 tl.dot per half block (the low nibbles hold the first half, as for int4)
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rj = tl.arange(0, G // 2)
        mm = rm[:, None] < M
        nm = rn[None, :] < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for g in range(0, NG):
            k0 = g * G
            xl = tl.load(x_ptr + rm[:, None] * sxm + (k0 + rj[None, :]) * sxk, mask=mm, other=0.0)
            xh = tl.load(x_ptr + rm[:, None] * sxm + (k0 + G // 2 + rj[None, :]) * sxk, mask=mm,
                         other=0.0)
            b = tl.load(w_ptr + rn[None, :] * swn + (g * (G // 2) + rj[:, None]), mask=nm,
                        other=0).to(tl.int32)
            lo = b & 15
            hi = (b >> 4) & 15
            if BUG == 2:
                lo = tl.minimum(lo + 1, 15)
            gi = g
            if BUG == 1:
                gi = (g + 1) % NG
            s = tl.load(s_ptr + rn * NG + gi, mask=rn < N, other=0.0)
            wl = (tl.load(t_ptr + lo) * s[None, :]).to(xl.dtype)
            wh = (tl.load(t_ptr + hi) * s[None, :]).to(xh.dtype)
            acc = tl.dot(xh, wh, tl.dot(xl, wl, acc, input_precision="ieee"), input_precision="ieee")  # pinned IEEE
        tl.store(y_ptr + rm[:, None] * sym + rn[None, :] * syn, acc.to(y_ptr.dtype.element_ty),
                 mask=mm & nm)


# ----------------------------------------------------------------------------- launchers


def _check_x(x: torch.Tensor, K: int, what: str):
    _need_cuda(x, what)
    if x.dim() != 2 or x.shape[1] != K:
        raise QuantKernelError(f"{what}: x must be [M, {K}], got {tuple(x.shape)}")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise QuantKernelError(f"{what}: activations must be float16 or bfloat16, got {x.dtype}")


def matmul_w8(x: torch.Tensor, qw: QuantWeight, inject: Optional[str] = None) -> torch.Tensor:
    """``x @ w.T`` with an int8 weight dequantized per output channel, accumulated in float32.

    Args:
        x: the ``[M, K]`` float16 or bfloat16 activations.
        qw: the quantized ``[N, K]`` weight.
        inject: the name of a bug to compile in deliberately (``BUGS``), for the tests; None for the real
            kernel.

    Returns:
        The ``[M, N]`` output.

    Raises:
        QuantKernelError: without Triton or CUDA or for activations of the wrong shape or dtype.
    """
    N, K = qw.shape
    _check_x(x, K, "int8 matmul")
    M = x.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, BK, nw, ns = _tiles(M, "w8", torch.cuda.get_device_capability(x.device))
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _w8_kernel[grid](x, qw.data, qw.scale, y, M, N, K, x.stride(0), x.stride(1),
                     qw.data.stride(0), qw.data.stride(1), y.stride(0), y.stride(1),
                     BM=BM, BN=BN, BK=BK, BUG=_bug("w8", inject), BF16=x.dtype == torch.bfloat16,
                     num_warps=nw, num_stages=ns, enable_fp_fusion=False)
    return y


def matmul_w4(x: torch.Tensor, qw: QuantWeight, inject: Optional[str] = None) -> torch.Tensor:
    """``x @ w.T`` with a grouped int4 weight (act order applied first when the weight has one).

    Args:
        x: the ``[M, K]`` float16 or bfloat16 activations.
        qw: the quantized ``[N, K]`` weight.
        inject: the name of a bug to compile in deliberately (``BUGS``), for the tests; None for the real
            kernel.

    Returns:
        The ``[M, N]`` output.

    Raises:
        QuantKernelError: without Triton or CUDA, for activations of the wrong shape or dtype, or a zero point format
            whose weight has none.
    """
    N, K = qw.shape
    _check_x(x, K, "int4 matmul")
    if qw.perm is not None:
        x = x[:, qw.perm.to(x.device)].contiguous()     # act order: kernel input k = perm[k]
    M = x.shape[0]
    G = qw.fmt.group
    zp = qw.fmt.zp
    if zp and qw.zero is None:
        raise QuantKernelError(f"{qw.fmt.spec}: the weight has no zero points")
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, _, nw, ns = _tiles(M, "w4")
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _w4_kernel[grid](x, qw.data, qw.scale, qw.zero if zp else qw.scale, y, M, N, K, K // G,
                     x.stride(0), x.stride(1), qw.data.stride(0), y.stride(0), y.stride(1),
                     BM=BM, BN=BN, G=G, BUG=_bug("w4", inject), BF16=x.dtype == torch.bfloat16,
                     ZP=zp, num_warps=nw, num_stages=ns, enable_fp_fusion=False)
    return y


_NF4_TABLES = {}


def matmul_nf4(x: torch.Tensor, qw: QuantWeight, inject: Optional[str] = None) -> torch.Tensor:
    """``x @ w.T`` with a grouped NF4 weight.

    Args:
        x: the ``[M, K]`` float16 or bfloat16 activations.
        qw: the quantized ``[N, K]`` weight.
        inject: the name of a bug to compile in deliberately (``BUGS``), for the tests; None for the real
            kernel.

    Returns:
        The ``[M, N]`` output.

    Raises:
        QuantKernelError: without Triton or CUDA or for activations of the wrong shape or dtype.
    """
    from .formats import NF4
    N, K = qw.shape
    _check_x(x, K, "nf4 matmul")
    M = x.shape[0]
    G = qw.fmt.group
    t = _NF4_TABLES.get(x.device)
    if t is None:
        t = _NF4_TABLES[x.device] = torch.tensor(NF4, dtype=torch.float32, device=x.device)
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, _, nw, ns = _tiles(M, "w4")
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _nf4_kernel[grid](x, qw.data, qw.scale, t, y, M, N, K, K // G, x.stride(0), x.stride(1),
                      qw.data.stride(0), y.stride(0), y.stride(1), BM=BM, BN=BN, G=G,
                      BUG=_bug("nf4", inject), num_warps=nw, num_stages=ns, enable_fp_fusion=False)
    return y


def quant_act_i8(x: torch.Tensor, inject: Optional[str] = None) -> QuantAct:
    """Per token (row) INT8 quantization: scale = amax / 127 (correctly rounded float32
    division), codes = round half to even of x / scale, in [-127, 127]."""
    _need_cuda(x, "int8 activation quantizer")
    M, K = x.shape
    q = torch.empty((M, K), device=x.device, dtype=torch.int8)
    s = torch.empty((M,), device=x.device, dtype=torch.float32)
    bug = 3 if inject == "act_truncate" else 0
    _quant_i8_rows[(M,)](x, q, s, K, x.stride(0), x.stride(1), BLOCK=1024, BUG=bug,
                         num_warps=4, enable_fp_fusion=False)
    return QuantAct(parse("int8_dyn"), q, s)


def i8_accumulator_plan(qw: QuantWeight):
    """The range contract of the `i8` kernel's int32 accumulator for this weight (kernel/accwidth.py):
    per output channel L1 norms of the int8 codes, computed once on the weight's device and cached
    on the object (keyed by storage, version and shape), against the int8 activation bound 128."""
    from ..kernel import accwidth
    d = qw.data
    key = (d.device.type, d.data_ptr(), d._version, tuple(d.shape))
    hit = getattr(qw, "_acc_plan", None)
    if hit is not None and hit[0] == key:
        return hit[1]
    l1 = d.to(torch.int32).abs().sum(dim=1, dtype=torch.int64).cpu().tolist() if d.numel() else [0] * d.shape[0]
    wmax = int(d.to(torch.int32).abs().max()) if d.numel() else 0
    plan = accwidth.plan_from_norms(l1, d.shape[1], accwidth.INT8_MAG, wmax)
    qw._acc_plan = (key, plan)
    return plan


def check_i8_accumulator(xq: QuantAct, qw: QuantWeight):
    """Refuse (TS1341) an `i8` call whose int32 accumulator could wrap. Free when the weight's plan
    is int32 against any int8 activation (the usual case: no read of the activations); otherwise
    this call's max |a| is read once and the triangle bound max|a| * max_n L1_n must fit int32."""
    from ..kernel import accwidth
    plan = i8_accumulator_plan(qw)
    if plan.width == "int32":
        return plan
    x = xq.data
    amax = int(x.to(torch.int32).abs().max()) if x.numel() else 0
    if amax * plan.l1_max <= accwidth.INT32_MAX:
        return plan
    raise accwidth.AccumulatorWidthError(
        f"int8 matmul: K = {plan.k}, max |a| = {amax} and the largest channel L1 norm "
        f"{plan.l1_max} give a bound {amax * plan.l1_max} above 2**31 - 1: the kernel's int32 "
        f"accumulator could wrap, so the call is refused")


def matmul_i8(xq: QuantAct, qw: QuantWeight, out_dtype=torch.float16,
              inject: Optional[str] = None) -> torch.Tensor:
    """int8 activations times an int8 weight, accumulated in int32 and scaled.

    Args:
        xq: the quantized activations.
        qw: the quantized ``[N, K]`` weight.
        out_dtype: the output dtype.
        inject: the name of a bug to compile in deliberately (``BUGS``), for the tests; None for the real
            kernel.

    Returns:
        The ``[M, N]`` output.

    Raises:
        QuantKernelError: without Triton or CUDA or for operands that are not int8; TS1341 when the int32 accumulator
            could wrap.
    """
    N, K = qw.shape
    x = xq.data
    _need_cuda(x, "int8 matmul")
    if x.dtype != torch.int8 or qw.data.dtype != torch.int8:
        raise QuantKernelError(f"int8 matmul: needs int8 operands, got {x.dtype} and {qw.data.dtype}")
    check_i8_accumulator(xq, qw)
    M = x.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=out_dtype)
    BM, BN, BK, nw, ns = _tiles(M, "fp8")
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    bug = _bug("i8", inject) if inject != "act_truncate" else 0
    _i8_kernel[grid](x, xq.scale, qw.data, qw.scale, y, M, N, K, x.stride(0), x.stride(1),
                     qw.data.stride(0), qw.data.stride(1), y.stride(0), y.stride(1),
                     BM=BM, BN=BN, BK=BK, BUG=bug, num_warps=nw, num_stages=ns,
                     enable_fp_fusion=False)
    return y


def quant_act_fp8_groups(x: torch.Tensor, block: int = 128) -> QuantAct:
    """Per token and per `block` inputs FP8 E4M3 quantization (the activation side of
    `fp8_e4m3:b128`): scale = amax / 448 per group, codes round to nearest even, saturating."""
    _need_cuda(x, "fp8 group activation quantizer")
    _need_cc(x, "fp8 group activation quantizer")
    M, K = x.shape
    if K % block:
        raise QuantKernelError(f"fp8 block activations need K a multiple of {block}, got {K}")
    q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, K // block), device=x.device, dtype=torch.float32)
    _quant_fp8_groups[(M, K // block)](x, q, s, K, K // block, x.stride(0), x.stride(1),
                                       FMAX=448.0, B=block, VIA16=_CAST_VIA_F16, num_warps=4,
                                       enable_fp_fusion=False)
    return QuantAct(parse("fp8_e4m3:b128"), q, s)


def matmul_fp8_block(xq: QuantAct, qw: QuantWeight, out_dtype=torch.float16,
                     inject: Optional[str] = None) -> torch.Tensor:
    """FP8 activations times an FP8 weight with 128 wide block scales.

    Args:
        xq: the quantized activations.
        qw: the quantized ``[N, K]`` weight.
        out_dtype: the output dtype.
        inject: the name of a bug to compile in deliberately (``BUGS``), for the tests; None for the real
            kernel.

    Returns:
        The ``[M, N]`` output.

    Raises:
        QuantKernelError: without Triton or CUDA, TS1890 below the GPU generation it needs, or K not a multiple of the
            block.
    """
    N, K = qw.shape
    x = xq.data
    _need_cuda(x, "fp8 block matmul")
    _need_cc(x, "fp8 block matmul")
    B = qw.fmt.group
    if K % B:
        raise QuantKernelError(f"fp8 block matmul needs K a multiple of {B}, got {K}")
    M = x.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=out_dtype)
    BM, BN, _, nw, ns = _tiles(M, "fp8")
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _fp8b_kernel[grid](x, xq.scale, qw.data, qw.scale, y, M, N, K, K // B, x.stride(0),
                       x.stride(1), qw.data.stride(0), qw.data.stride(1), y.stride(0),
                       y.stride(1), BM=BM, BN=BN, B=B, BUG=_bug("fp8b", inject),
                       ONE_BLOCK=B % BN == 0, WIDEN=_widen8(x), num_warps=nw, num_stages=ns,
                       enable_fp_fusion=False)
    return y


def quant_act_fp8(x: torch.Tensor, elem: str) -> QuantAct:
    """Per token (row) FP8 quantization: scale = amax / max (correctly rounded float32 division),
    codes = round to nearest even of x / scale, saturating."""
    from .formats import FP8
    _need_cuda(x, "fp8 activation quantizer")
    _need_cc(x, "fp8 activation quantizer")
    M, K = x.shape
    dt = torch.float8_e4m3fn if elem == "e4m3" else torch.float8_e5m2
    q = torch.empty((M, K), device=x.device, dtype=dt)
    s = torch.empty((M,), device=x.device, dtype=torch.float32)
    _quant_fp8_rows[(M,)](x, q, s, K, x.stride(0), x.stride(1), FMAX=FP8[elem].max_finite,
                          BLOCK=1024, VIA16=_CAST_VIA_F16, num_warps=4, enable_fp_fusion=False)
    return QuantAct(parse(f"fp8_{elem}:channel"), q, s)


def quant_act_fp4(x: torch.Tensor, kind: str) -> QuantAct:
    """FP4 activations: NVFP4 (block 16, E4M3 block scale over a per call tensor scale amax /
    (448 * 6)) or MXFP4 (block 32, E8M0 scale 2^(floor(log2 amax) - 2))."""
    _need_cuda(x, "fp4 activation quantizer")
    fmt = parse(kind)
    if fmt.kind == "nvfp4":    # its block scales are float8 E4M3 (tl.float8e4nv): no such type below sm_89
        _need_cc(x, "nvfp4 activation quantizer")
    M, K = x.shape
    G = fmt.group
    if K % 128:
        raise QuantKernelError(f"fp4 activations need K a multiple of 128, got {K}")
    q = torch.empty((M, K // 2), device=x.device, dtype=torch.uint8)
    ts = None
    am = s = None
    if fmt.kind == "nvfp4":
        am = x.abs().amax().float().reshape(1)          # exact: a float16 or bfloat16 value
        ts = torch.empty((1,), device=x.device, dtype=torch.float32)
        s = torch.empty((M, K // G), device=x.device, dtype=torch.float8_e4m3fn)
    else:
        s = torch.empty((M, K // G), device=x.device, dtype=torch.uint8)
    NB = 128 // G
    _quant_fp4_rows[(M, K // 128)](x, q, s, am if am is not None else s,
                                   ts if ts is not None else s, K, x.stride(0),
                                   x.stride(1), G=G, NB=NB, FMT_NV=fmt.kind == "nvfp4",
                                   num_warps=4, enable_fp_fusion=False)
    return QuantAct(fmt, q, s, ts)


def matmul_fp8(xq: QuantAct, qw: QuantWeight, out_dtype=torch.float16,
               inject: Optional[str] = None) -> torch.Tensor:
    """FP8 activations times an FP8 weight with channel or tensor scales.

    Args:
        xq: the quantized activations.
        qw: the quantized ``[N, K]`` weight.
        out_dtype: the output dtype.
        inject: the name of a bug to compile in deliberately (``BUGS``), for the tests; None for the real
            kernel.

    Returns:
        The ``[M, N]`` output.

    Raises:
        QuantKernelError: without Triton or CUDA, TS1890 below the GPU generation it needs, or operands of different FP8
            dtypes.
    """
    N, K = qw.shape
    x = xq.data
    _need_cuda(x, "fp8 matmul")
    _need_cc(x, "fp8 matmul")
    if x.dtype != qw.data.dtype:
        raise QuantKernelError(f"fp8 matmul: activation {x.dtype} and weight {qw.data.dtype} differ")
    M = x.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=out_dtype)
    BM, BN, BK, nw, ns = _tiles(M, "fp8")
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _fp8_kernel[grid](x, xq.scale, qw.data, qw.scale, y, M, N, K, x.stride(0), x.stride(1),
                      qw.data.stride(0), qw.data.stride(1), y.stride(0), y.stride(1),
                      BM=BM, BN=BN, BK=BK, SW_CHANNEL=qw.fmt.scale == "channel",
                      BUG=_bug("fp8", inject), WIDEN=_widen8(x), num_warps=nw, num_stages=ns,
                      enable_fp_fusion=False)
    return y


def matmul_fp4(xq: QuantAct, qw: QuantWeight, out_dtype=torch.float16,
               inject: Optional[str] = None) -> torch.Tensor:
    """NVFP4 or MXFP4 activations times a weight of the same format.

    Args:
        xq: the quantized activations.
        qw: the quantized ``[N, K]`` weight.
        out_dtype: the output dtype.
        inject: the name of a bug to compile in deliberately (``BUGS``), for the tests; None for the real
            kernel.

    Returns:
        The ``[M, N]`` output.

    Raises:
        QuantKernelError: without Triton or CUDA, TS1890 for NVFP4 below sm_100 (NVFP4_MIN_CC), for formats that
            differ, or K not a multiple of the block.
    """
    N, K = qw.shape
    if xq.fmt.kind != qw.fmt.kind:
        raise QuantKernelError(f"fp4 matmul: activations {xq.fmt.kind}, weights {qw.fmt.kind}")
    x = xq.data
    _need_cuda(x, "fp4 matmul")
    M = x.shape[0]
    G = qw.fmt.group
    nv = qw.fmt.kind == "nvfp4"
    if nv:
        _need_cc(x, "nvfp4 matmul", NVFP4_MIN_CC)
    y = torch.empty((M, N), device=x.device, dtype=out_dtype)
    BM, BN, BK, nw, ns = _tiles(M, "fp4")
    if K % BK:
        raise QuantKernelError(f"fp4 matmul needs K a multiple of {BK}, got {K}")
    tsx = xq.tensor_scale if nv else qw.scale
    tsw = qw.tensor_scale if nv else qw.scale
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _fp4_kernel[grid](x, xq.scale, qw.data, qw.scale, tsx, tsw, y, M, N, K, K // G,
                      y.stride(0), y.stride(1), BM=BM, BN=BN, BK=BK, G=G, FMT_NV=nv,
                      BUG=_bug("fp4", inject), num_warps=nw, num_stages=ns,
                      enable_fp_fusion=False)
    return y


def kernel_kind(spec) -> str:
    """The kernel family of a format: ``w8``, ``i8``, ``w4``, ``fp8``, ``fp8b``, ``fp4`` or ``nf4``.

    Args:
        spec: a format spec or ``Format``.

    Returns:
        The family name.
    """
    fmt = parse(spec) if isinstance(spec, str) else spec
    if fmt.kind == "fp8" and fmt.scale == "block":
        return "fp8b"
    return {"int8": "w8", "int8_dyn": "i8", "int4": "w4", "fp8": "fp8", "nvfp4": "fp4",
            "mxfp4": "fp4", "nf4": "nf4"}[fmt.kind]


def quantized_matmul(x: torch.Tensor, qw: QuantWeight, inject: Optional[str] = None,
                     return_act: bool = False):
    """y = x @ dequant(W)^T on the kernel for qw's format; activations are quantized first for
    FP8 and FP4. Returns y (and the QuantAct the matmul read, with return_act)."""
    k = kernel_kind(qw.fmt)
    act = None
    if k == "w8":
        y = matmul_w8(x, qw, inject)
    elif k == "w4":
        y = matmul_w4(x, qw, inject)
    elif k == "nf4":
        if qw.perm is not None:
            x = x[:, qw.perm.to(x.device)].contiguous()
        y = matmul_nf4(x, qw, inject)
    elif k == "i8":
        _check_x(x, qw.shape[1], "int8 matmul")
        act = quant_act_i8(x, inject)
        y = matmul_i8(act, qw, x.dtype, inject)
    elif k == "fp8b":
        _check_x(x, qw.shape[1], "fp8 block matmul")
        act = quant_act_fp8_groups(x, qw.fmt.group)
        y = matmul_fp8_block(act, qw, x.dtype, inject)
    elif k == "fp8":
        _check_x(x, qw.shape[1], "fp8 matmul")
        act = quant_act_fp8(x, qw.fmt.elem)
        y = matmul_fp8(act, qw, x.dtype, inject)
    elif k == "fp4":
        _check_x(x, qw.shape[1], "fp4 matmul")
        if qw.fmt.kind == "nvfp4":     # before the activation quantizer, whose E4M3 block scales
            _need_cc(x, "nvfp4 matmul", NVFP4_MIN_CC)      # Triton cannot compile it on sm_89 or sm_90
        act = quant_act_fp4(x, qw.fmt.spec)
        y = matmul_fp4(act, qw, x.dtype, inject)
    else:  # pragma: no cover
        raise FormatError(f"no kernel for {qw.fmt.spec}")
    return (y, act) if return_act else y
