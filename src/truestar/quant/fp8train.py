"""FP8 training linear layers on the FP8 tensor cores, checked against float64 (gap G22).

``FP8TrainLinear`` runs the three GEMMs of a linear layer's training step in FP8 E4M3 with float32
accumulation, on Truestar's own FP8 kernel (``quant.kernels.matmul_fp8``, native ``mma ... e4m3``
on sm_89 and up):

| GEMM | left operand (per row scale) | right operand (per tensor scale) | result |
|---|---|---|---|
| forward y = x W^T | x, E4M3 per token | W, E4M3 per tensor | [M, N] in x's dtype |
| input gradient dX = dY W | dY, E4M3 per token | W^T: the forward's own codes, transposed | [M, K] |
| weight gradient dW = dY^T X | dY^T, E4M3 per output channel | X^T, E4M3 per tensor | [N, K] in W's dtype |

The weight is quantized once per step with one tensor scale, so W and W^T hold the same values and
the input gradient is the gradient of the very weight the forward multiplied by (the invariant
truestar.lpgemm checks, TS1043; a per channel weight scale would break it).

Verification: the first call of every new (M, N, K, dtype) checks all three GEMMs against the exact
float64 product of the operands the kernel read (the codes and scales of its own quantizers), with
the per element bound of ``quant.verify`` (TS460), and checks every row quantizer and the weight
quantizer against the format's rounding rule exactly (TS461), the same schedule as every Truestar
kernel. Later calls run unchecked and fast. A failure raises ``QuantKernelMismatchError`` naming
the GEMM. The format's own loss (FP8 against float) is a separate verdict (truestar.lpgemm).

Results are deterministic and batch invariant per row (fixed tiles per M bucket, no split K).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn

from . import formats as F
from . import kernels as Q
from . import verify as V

FMAX = 448.0
_TENSOR = F.parse("fp8_e4m3:tensor")

if Q.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _quant_tensor_e4m3(x_ptr, s_ptr, q_ptr, R, C, sr, sc, BR: tl.constexpr, BC: tl.constexpr,
                           VIA16: tl.constexpr = False):
        # codes of x / s (one float32 scale): the quotient rounded to odd, then to nearest even on
        # the E4M3 grid (Q._fp8_grid), one correct rounding of the exact quotient; the cast to
        # float8 after it is exact on every GPU (VIA16: the route below sm_90, a test hook)
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        m = (r[:, None] < R) & (c[None, :] < C)
        v = tl.load(x_ptr + r[:, None] * sr + c[None, :] * sc, mask=m, other=0.0).to(tl.float32)
        s = tl.load(s_ptr)
        q = Q._div_odd(v, tl.where(s > 0, s, 1.0))
        q = Q._fp8_clamp_grid(q, 448.0)
        if VIA16:
            q = q.to(tl.float16)
        tl.store(q_ptr + r[:, None] * C + c[None, :], q.to(tl.float8e4nv), mask=m)

    @triton.jit
    def _amax_rows_cols(a_ptr, R, C, sr, sc, rmax_ptr, cmax_ptr, BR: tl.constexpr, BC: tl.constexpr,
                        COLS: tl.constexpr):
        # per row (and per column) amax of |a| in one read: the float32 bits of non negative values
        # order as int32, so an integer atomic max is exact and independent of the order
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        m = (r[:, None] < R) & (c[None, :] < C)
        v = tl.abs(tl.load(a_ptr + r[:, None] * sr + c[None, :] * sc, mask=m, other=0.0).to(tl.float32))
        tl.atomic_max(rmax_ptr + r, tl.max(v, axis=1).to(tl.int32, bitcast=True), mask=r < R)
        if COLS:
            tl.atomic_max(cmax_ptr + c, tl.max(v, axis=0).to(tl.int32, bitcast=True), mask=c < C)

    @triton.jit
    def _quant_dual(a_ptr, R, C, sr, sc, srow_ptr, scol_ptr, q_ptr, qt_ptr, ROW: tl.constexpr,
                    TCOL: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr, VIA16: tl.constexpr = False):
        # one read of a tile, two E4M3 outputs: a [R, C] with per row (ROW 1) or one (ROW 2) scale,
        # and a^T [C, R] with per column (TCOL 1) or one (TCOL 2) scale; each code the same single
        # rounding of the exact quotient as the separate quantizers (round to odd, then the grid)
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        m = (r[:, None] < R) & (c[None, :] < C)
        v = tl.load(a_ptr + r[:, None] * sr + c[None, :] * sc, mask=m, other=0.0).to(tl.float32)
        if ROW == 1:
            s = tl.load(srow_ptr + r, mask=r < R, other=1.0)[:, None]
        else:
            s = tl.load(srow_ptr)
        q = Q._div_odd(v, tl.where(s > 0, s, 1.0))
        q = Q._fp8_clamp_grid(q, 448.0)
        if VIA16:
            q = q.to(tl.float16)
        tl.store(q_ptr + r[:, None] * C + c[None, :], q.to(tl.float8e4nv), mask=m)
        if TCOL != 0:
            if TCOL == 1:
                t = tl.load(scol_ptr + c, mask=c < C, other=1.0)[None, :]
            else:
                t = tl.load(scol_ptr)
            qt = Q._div_odd(v, tl.where(t > 0, t, 1.0))
            qt = Q._fp8_clamp_grid(qt, 448.0)
            if VIA16:
                qt = qt.to(tl.float16)
            tl.store(qt_ptr + c[:, None] * R + r[None, :], tl.trans(qt).to(tl.float8e4nv),
                     mask=(c[:, None] < C) & (r[None, :] < R))


def dual_quant(a: torch.Tensor, row: str, tcol: Optional[str]):
    """Fused quantizers for a 2D tensor [R, C] (any strides), two passes over it in all: (codes
    [R, C], their scales, codes of a^T [C, R] or None, their scales). ``row``: "row" (per row
    scales, as quant_act_fp8) or "tensor" (one scale, as quantize_tensor); ``tcol``: None,
    "col" (a^T per row, so per column of a, as quant_act_fp8(a.t())) or "tensor". Bit for bit
    the codes and scales of those separate passes (tests/test_fp8train.py)."""
    Q._need_cc(a, "fp8 training quantizer")     # TS1890 below sm_89, before Triton compiles
    R, C = a.shape
    dev = a.device
    rmax = torch.zeros(R, device=dev, dtype=torch.int32)
    cmax = torch.zeros(C if tcol == "col" else 1, device=dev, dtype=torch.int32)
    BR, BC = 32, 128
    grid = (triton.cdiv(R, BR), triton.cdiv(C, BC))
    _amax_rows_cols[grid](a, R, C, a.stride(0), a.stride(1), rmax, cmax, BR=BR, BC=BC,
                          COLS=tcol == "col", num_warps=4, enable_fp_fusion=False)
    ramax = rmax.view(torch.float32)
    tensor = None
    if row == "tensor" or tcol == "tensor":
        tensor = F.div_f32_rn(ramax.max().reshape(1), FMAX).to(torch.float32)
    srow = F.div_f32_rn(ramax, FMAX).to(torch.float32) if row == "row" else tensor
    scol = None
    if tcol == "col":
        scol = F.div_f32_rn(cmax.view(torch.float32), FMAX).to(torch.float32)
    elif tcol == "tensor":
        scol = tensor
    q = torch.empty((R, C), device=dev, dtype=torch.float8_e4m3fn)
    qt = torch.empty((C, R), device=dev, dtype=torch.float8_e4m3fn) if tcol else q
    _quant_dual[grid](a, R, C, a.stride(0), a.stride(1), srow, scol if scol is not None else srow, q, qt,
                      ROW=1 if row == "row" else 2, TCOL={None: 0, "col": 1, "tensor": 2}[tcol],
                      BR=BR, BC=BC, VIA16=Q._CAST_VIA_F16, num_warps=4, enable_fp_fusion=False)
    return q, srow, (qt if tcol else None), scol


def quantize_tensor(t: torch.Tensor) -> F.QuantWeight:
    """A 2D tensor [R, C] (any strides) as E4M3 [R, C] with one float32 scale amax / 448
    (correctly rounded), codes the round to nearest even of t / scale, saturating: the format's
    rule, computed on the device."""
    Q._need_cc(t, "fp8 tensor quantizer")
    R, C = t.shape
    am = t.abs().amax().to(torch.float32).reshape(1)
    s = F.div_f32_rn(am, FMAX).to(torch.float32)
    q = torch.empty((R, C), device=t.device, dtype=torch.float8_e4m3fn)
    BR, BC = 32, 128
    _quant_tensor_e4m3[(triton.cdiv(R, BR), triton.cdiv(C, BC))](t, s, q, R, C, t.stride(0), t.stride(1),
                                                                  BR=BR, BC=BC, VIA16=Q._CAST_VIA_F16,
                                                                  num_warps=4,
                                                                  enable_fp_fusion=False)
    return F.QuantWeight(_TENSOR, (R, C), q, s)


def _transpose(qw: F.QuantWeight) -> F.QuantWeight:
    """W^T with the same codes and the same tensor scale: exact, nothing requantized."""
    n, k = qw.shape
    codes = qw.data.view(torch.uint8).t().contiguous().view(torch.float8_e4m3fn)
    return F.QuantWeight(_TENSOR, (k, n), codes, qw.scale)


def _check_tensor_quantizer(t: torch.Tensor, qw: F.QuantWeight) -> int:
    """Values of quantize_tensor's codes against the format's rule (E4M3.encode of the exact
    quotient). Values, not bit patterns: a negative quotient that rounds to zero is the code 0x80
    (negative zero) on the GPU and 0 in the table, the same value (found 11-29 on the G14)."""
    s = qw.scale.to(F.F64)
    want = F.E4M3.decode(F.E4M3.encode(torch.where(s > 0, t.to(F.F64) / s, torch.zeros_like(t, dtype=F.F64))))
    got = F.E4M3.decode(qw.data.view(torch.uint8).long())
    return int((want != got).sum())


class _Checked:
    seen: Dict[Tuple, bool] = {}


def _verify(name: str, a_src: torch.Tensor, act: F.QuantAct, qw: F.QuantWeight, y: torch.Tensor,
            w_src: Optional[torch.Tensor] = None) -> None:
    chk = V.check_matmul(a_src, qw, y, act, name)
    bad = _check_tensor_quantizer(w_src, qw) if w_src is not None else 0
    if bad:
        chk.quantizer_mismatches += bad
    if not chk.ok:
        raise V.QuantKernelMismatchError(chk)


_ROWS = F.parse("fp8_e4m3:channel")      # a QuantAct with per row scales (quant_act_fp8's format)


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, verify, inject):
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        M, K = x2.shape
        N = w.shape[0]
        key = (M, N, K, x2.dtype, w.dtype)
        check = verify and key not in _Checked.seen
        # fused quantizers: x per token and X^T per tensor in one pass, W and W^T per tensor in one
        xq, xs, xtq, xts = dual_quant(x2, "row", "tensor")
        wq_, ws, wtq, _ = dual_quant(w.detach(), "tensor", "tensor")
        xa = F.QuantAct(_ROWS, xq, xs)
        wq = F.QuantWeight(_TENSOR, (N, K), wq_, ws)
        y = Q.matmul_fp8(xa, wq, x2.dtype, inject.get("fwd"))
        if check:
            _verify("fp8 train forward y = x W^T", x2, xa, wq, y, w.detach())
            if not torch.equal(wtq.view(torch.uint8), wq_.view(torch.uint8).t()):
                chk = V.check_matmul(x2, wq, y, xa, "fp8 train W^T codes")
                chk.quantizer_mismatches += int((wtq.view(torch.uint8) != wq_.view(torch.uint8).t()).sum())
                raise V.QuantKernelMismatchError(chk)
        ctx.save_for_backward(x2, w)
        ctx.wt = F.QuantWeight(_TENSOR, (K, N), wtq, ws)          # W^T: the forward's own values
        ctx.xt = F.QuantWeight(_TENSOR, (K, M), xtq, xts)         # X^T, one tensor scale
        ctx.check, ctx.key, ctx.inject, ctx.has_b = check, key, inject, b is not None
        if b is not None:
            y = y + b.to(y.dtype)
        return y.reshape(*lead, N)

    @staticmethod
    def backward(ctx, gy):
        x2, w = ctx.saved_tensors
        M, K = x2.shape
        N = w.shape[0]
        g2 = gy.reshape(M, N).to(x2.dtype).contiguous()
        # fused: dY per token and dY^T per output channel in one pass over dY
        gq, gs, gtq, gts = dual_quant(g2, "row", "col")
        dxa = F.QuantAct(_ROWS, gq, gs)
        wt = ctx.wt
        dx = Q.matmul_fp8(dxa, wt, x2.dtype, ctx.inject.get("dx"))
        gt = g2.t()                                              # dY^T [N, M], per output channel
        dwa = F.QuantAct(_ROWS, gtq, gts)
        xt = ctx.xt
        dw = Q.matmul_fp8(dwa, xt, w.dtype if w.dtype in (torch.float16, torch.bfloat16) else x2.dtype,
                          ctx.inject.get("dw"))
        if ctx.check:
            _verify("fp8 train input gradient dX = dY W", g2, dxa, wt, dx)
            _verify("fp8 train weight gradient dW = dY^T X", gt, dwa, xt, dw, x2.t())
            _Checked.seen[ctx.key] = True
        db = g2.sum(0).to(w.dtype) if ctx.has_b else None
        return dx.reshape(*gy.shape[:-1], K), dw.to(w.dtype), db, None, None


class FP8TrainLinear(nn.Module):
    """nn.Linear whose training GEMMs run in FP8 E4M3 (module docstring). Activations float16 or
    bfloat16 on CUDA; the master weight stays in its own dtype (the optimizer updates it)."""

    def __init__(self, lin: nn.Linear, verify: bool = True):
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias
        self.verify = verify
        self.inject: Dict[str, str] = {}      # tests only: {"fwd" | "dx" | "dw": kernels.BUGS["fp8"] name}

    @property
    def in_features(self) -> int:
        """The input width of the wrapped linear."""
        return self.weight.shape[1]

    @property
    def out_features(self) -> int:
        """The output width of the wrapped linear."""
        return self.weight.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The FP8 linear of ``x`` (float16 or bfloat16 on CUDA), checked against float64 on the
        first step of each shape."""
        if x.dtype not in (torch.float16, torch.bfloat16) or not x.is_cuda:
            raise Q.QuantKernelError(f"FP8 training needs float16 or bfloat16 CUDA activations, got "
                                     f"{x.dtype} on {x.device.type} (no fallback)")
        return _FP8LinearFn.apply(x, self.weight, self.bias, self.verify, self.inject)


def convert(model: nn.Module, skip=("lm_head",), verify: bool = True) -> nn.Module:
    """Replace every nn.Linear of ``model`` (in place, except ``skip``) by FP8TrainLinear sharing its
    parameters, so an optimizer built before or after the conversion updates the same tensors."""
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and not any(name == s or name.startswith(s + ".") for s in skip):
            parent, _, leaf = name.rpartition(".")
            setattr(model.get_submodule(parent) if parent else model, leaf, FP8TrainLinear(mod, verify))
    return model
