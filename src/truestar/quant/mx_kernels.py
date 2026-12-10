"""MX block scaled matmul on CUDA through `tl.dot_scaled`, checked against the exact MX reference.

y[M, N] = dequant(A)[M, K] @ dequant(B)[N, K]^T for A and B in the same or different MX formats
(`truestar.quant.mx`): element codes one per byte, one UE8M0 scale per 32 inputs. The kernel is
one `tl.dot_scaled` per K tile with a float32 accumulator; Triton picks the MMA, and which formats
run natively on a GPU is measured, not assumed (`probe` and docs/QUANT.md).

Verdict (a) uses the bound of `truestar.quant.verify` (float32 accumulation of exact products).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch

from .formats import F64, FormatError
from .mx import BLOCK, MXTensor

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None

TRITON_NAME = {"mxfp8_e4m3": "e4m3", "mxfp8_e5m2": "e5m2"}

if triton is not None:
    @triton.jit
    def _mx_kernel(a_ptr, sa_ptr, b_ptr, sb_ptr, y_ptr, M, N, K, KS,
                   FA: tl.constexpr, FB: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        rs = tl.arange(0, BK // 32)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            a = tl.load(a_ptr + rm[:, None] * K + (k0 + rk[None, :]), mask=rm[:, None] < M, other=0)
            b = tl.load(b_ptr + rn[None, :] * K + (k0 + rk[:, None]), mask=rn[None, :] < N, other=0)
            sa = tl.load(sa_ptr + rm[:, None] * KS + (k0 // 32 + rs[None, :]), mask=rm[:, None] < M,
                         other=127)
            sb = tl.load(sb_ptr + rn[:, None] * KS + (k0 // 32 + rs[None, :]), mask=rn[:, None] < N,
                         other=127)
            acc = tl.dot_scaled(a, sa, FA, b, sb, FB, acc)
        tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def matmul(a: MXTensor, b: MXTensor, BM: int = 64, BN: int = 64, BK: int = 128) -> torch.Tensor:
    """float32 y = dequant(a) @ dequant(b)^T on CUDA (a [M, K], b [N, K]). An E4M3 operand on a GPU below
    sm_89 raises QuantKernelError TS1890 before Triton compiles (no float8 E4M3 type there)."""
    if triton is None:
        raise FormatError("MX matmul needs Triton")
    for t in (a, b):
        if t.fmt not in TRITON_NAME:
            raise FormatError(f"MX matmul formats: {', '.join(TRITON_NAME)}; got {t.fmt}")
        if t.codes.device.type != "cuda":
            raise FormatError("MX matmul runs on CUDA tensors")
    if "mxfp8_e4m3" in (a.fmt, b.fmt):
        # Triton has no float8 E4M3 type below sm_89 (A10G sm_86, 12-09: 'type fp8e4nv not supported in
        # this architecture' at compile); refused there with TS1890 first. E5M2 x E5M2 compiles on sm_86
        # and passes verdict (a) (ratio 0.00095, Triton 3.8), so it is not refused.
        from .kernels import _need_cc
        _need_cc(a.codes, "mxfp8_e4m3 matmul")
    M, K = a.codes.shape
    N, K2 = b.codes.shape
    if K != K2 or K % BK:
        raise FormatError(f"MX matmul needs equal K, a multiple of {BK}; got {K} and {K2}")
    ac = a.codes.to(torch.uint8).contiguous()
    bc = b.codes.to(torch.uint8).contiguous()
    sa = a.scale_codes.to(torch.uint8).contiguous()
    sb = b.scale_codes.to(torch.uint8).contiguous()
    y = torch.empty((M, N), device=ac.device, dtype=torch.float32)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _mx_kernel[grid](ac, sa, bc, sb, y, M, N, K, K // BLOCK, FA=TRITON_NAME[a.fmt],
                     FB=TRITON_NAME[b.fmt], BM=BM, BN=BN, BK=BK,
                     enable_fp_fusion=False)
    return y


def verdict(a: MXTensor, b: MXTensor, y: torch.Tensor) -> float:
    """Worst |y - ref| over the verdict (a) bound (float32 output); <= 1 is a correct kernel."""
    from .verify import LAMBDA, U32

    A = a.dequantize()
    B = b.dequantize()
    ref = A @ B.T
    S = A.abs() @ B.abs().T
    K = A.shape[1]
    u = 2.0 ** -24
    tol = u * ref.abs() + LAMBDA * math.sqrt(K) * U32 * S * (1 + u) + 2.0 ** -150
    err = (y.to(F64) - ref).abs()
    return float((err / tol).max())


def probe(device: str = "cuda") -> Dict[str, Optional[str]]:
    """Which MX format pairs compile and pass verdict (a) here, and the MMA in the PTX."""
    from . import mx

    out: Dict[str, Optional[str]] = {}
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(64, 256, generator=g)
    w = torch.randn(64, 256, generator=g)
    for f in TRITON_NAME:
        try:
            qa = mx.quantize(x, f)
            qb = mx.quantize(w, f)
            qa = MXTensor(qa.fmt, qa.codes.to(device), qa.scale_codes.to(device), qa.rule)
            qb = MXTensor(qb.fmt, qb.codes.to(device), qb.scale_codes.to(device), qb.rule)
            y = matmul(qa, qb)
            r = verdict(qa, qb, y)
            out[f] = f"ratio {r:.3g}" + ("" if r <= 1 else " FAILS")
        except Exception as e:  # recorded, never hidden
            out[f] = f"error: {type(e).__name__}: {str(e).splitlines()[0][:160]}"
    return out


class MXKernelMismatchError(AssertionError):
    """TS460: the MX kernel's output differs from the exact float64 product of its dequantized MX
    operands by more than the verdict (a) bound allows. Never ignored silently."""

    code = "TS460"

    def __init__(self, layer: str, shape, ratio: float):
        self.layer, self.shape, self.ratio = layer, tuple(shape), ratio
        super().__init__(f"TS460: MX kernel for {layer or 'an MX linear'} (M, N, K) = {self.shape} is "
                         f"{ratio:.4g}x its float64 bound (<= 1 is correct)")


class MXLinear(torch.nn.Module):
    """nn.Linear on an MX weight (an imported MXFP8 checkpoint, `quant/ckpt.py`): the activations are
    quantized to the weight's MX format by the exact rule of `truestar.quant.mx` (`act_rule`), the
    product runs on `matmul`, and the first call of every new input shape and dtype is checked against
    the float64 product of the dequantized operands (verdict a); a failure raises TS460."""

    def __init__(self, weight: MXTensor, bias: Optional[torch.Tensor] = None, name: str = "",
                 verify: bool = True, act_rule: str = "floor"):
        super().__init__()
        self.w = weight
        self.bias = None if bias is None else torch.nn.Parameter(bias.detach().clone(), requires_grad=False)
        self.name, self.verify, self.act_rule = name, verify, act_rule
        self.checks = []
        self._seen = set()

    @property
    def in_features(self) -> int:
        """The input width."""
        return self.w.codes.shape[1]

    @property
    def out_features(self) -> int:
        """The output width."""
        return self.w.codes.shape[0]

    def _apply(self, fn, *args, **kwargs):  # keep the MX weight on the module's device
        super()._apply(fn, *args, **kwargs)
        dev = fn(torch.zeros(1, device=self.w.codes.device)).device   # a dtype change keeps the device
        if dev != self.w.codes.device:
            self.w = MXTensor(self.w.fmt, self.w.codes.to(dev), self.w.scale_codes.to(dev), self.w.rule)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize the input to the MX format, multiply by the MX weight and add the bias.

        With ``verify``, each new input shape is checked once against the exact product.

        Args:
            x: the input, last dim ``in_features``.

        Returns:
            The output in ``x``'s dtype.

        Raises:
            MXKernelMismatchError: when the check finds the kernel off its bound.
            QuantKernelError: TS1890 for an MXFP8 E4M3 weight on a GPU below sm_89 (`matmul`).
        """
        from . import mx
        N, K = self.out_features, self.in_features
        shp = x.shape
        x2 = x.reshape(-1, K)
        a = mx.quantize(x2, self.w.fmt, self.act_rule)
        y = matmul(a, self.w)
        key = (x2.shape[0], x2.dtype)
        if self.verify and key not in self._seen:
            self._seen.add(key)
            r = verdict(a, self.w, y)
            self.checks.append(((x2.shape[0], N, K), r))
            if not r <= 1:
                raise MXKernelMismatchError(self.name, (x2.shape[0], N, K), r)
        y = y.to(x.dtype)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*shp[:-1], N)
