"""Quantized linear layers in the native model (``truestar.models``): parameter layout, the float64
reference and the device implementation of the IR op ``quant_linear``.

A quantized linear keeps its packed tensors as ordinary leaves of the parameter tree (so a loaded
model's tree holds exactly the checkpoint's codes and scales, never a dequantized copy):

| spec | ``qdata`` | ``qscale`` | ``qzero`` | ``qperm`` |
|---|---|---|---|---|
| ``int4:gG``, ``int4:gG:zp`` | uint8 [N, K / 2] (formats.QuantWeight packing) | float16 [N, K / G] | uint8 [N, K / G] with ``:zp`` | int64 [K] with act order |
| ``int8``, ``int8_dyn`` | int8 [N, K] | float32 [N] | | |
| ``fp8_e4m3:channel`` / ``:tensor``, ``fp8_e5m2:...`` | uint8 [N, K], the FP8 bits | float32 [N] or [1] | | |
| ``fp8_e4m3:b128`` | uint8 [N, K], the FP8 bits | float32 [ceil(N / 128), K / 128] | | |
| ``mxfp4`` | uint8 [N, K / 2], two E2M1 codes per byte (input 2i low) | uint8 UE8M0 [N, K / 32] | | |
| ``nvfp4`` | uint8 [N, K / 2], as mxfp4 | uint8, the E4M3 bits [N, K / 16] | float32 [1], the tensor scale | |

``ops.quant_linear`` becomes the IR op ``quant_linear``. The reference interpreter computes it in
float64 from the exactly dequantized weight (and, for the W8A8 and W4A4 formats, the activations
rounded by the format's own rule): the format's promise, the same as verdict (b) of docs/QUANT.md.
NVFP4 has no zero point; its ``qzero`` slot carries the float32 tensor scale. On CUDA
the compiled program runs the quantized kernel, and the first call of every input shape checks
that kernel against the exact float64 product of the very operands it read (verdict a, the per
element bound of ``quant.verify``), raising ``QuantKernelMismatchError`` (TS460 or TS461) on a
kernel bug. Elsewhere (CPU, float32 activations, which the kernels do not take, an FP4 input dim
that is not a multiple of 128, or NVFP4 below sm_100, where Triton cannot compile its E4M3 scaled
dot) it computes the float64 reference and rounds once to the activation dtype.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from . import formats as F

F64 = torch.float64
SUPPORTED = ("int4", "int8", "int8_dyn", "fp8", "nf4", "affine", "mxfp4", "nvfp4")
FP4 = ("mxfp4", "nvfp4")


def split_spec(quant: str) -> Tuple[str, bool]:
    """``"int4:g128:zp+perm"`` -> (``"int4:g128:zp"``, True): the format and whether an input
    permutation (GPTQ act order) is stored."""
    spec, _, flag = quant.partition("+")
    if flag not in ("", "perm"):
        raise F.FormatError(f"{quant!r}: the only flag is +perm")
    return spec, flag == "perm"


def param_layout(spec: str, n: int, k: int, perm: bool) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
    """{leaf name: (shape, dtype)} of a quantized linear's packed tensors (no bias)."""
    f = F.parse(spec)
    if f.kind not in SUPPORTED:
        raise F.FormatError(f"{f.spec}: the native model runs int4, int8, int8_dyn, fp8, nf4, affine, mxfp4 "
                            "and nvfp4 linears")
    if f.group and k % f.group:
        raise F.FormatError(f"{f.spec}: the input dim {k} is not a multiple of {f.group}")
    if f.kind in FP4:
        out = {"qdata": ((n, k // 2), torch.uint8), "qscale": ((n, k // f.group), torch.uint8)}
        if f.kind == "nvfp4":
            out["qzero"] = ((1,), torch.float32)
    elif f.kind == "int4":
        out = {"qdata": ((n, k // 2), torch.uint8), "qscale": ((n, k // f.group), torch.float16)}
        if f.zp:
            out["qzero"] = ((n, k // f.group), torch.uint8)
    elif f.kind == "nf4":
        out = {"qdata": ((n, k // 2), torch.uint8), "qscale": ((n, k // f.group), torch.float32)}
    elif f.kind == "affine":
        if (k * f.bits) % 8:
            raise F.FormatError(f"{f.spec}: K B = {k * f.bits} bits per row is not a whole number of bytes")
        ng = k // f.group if f.group else 1
        out = {"qdata": ((n, k * f.bits // 8), torch.uint8), "qscale": ((n, ng), torch.float32),
               "qzero": ((n, ng), torch.float32)}
    elif f.kind in ("int8", "int8_dyn"):
        out = {"qdata": ((n, k), torch.int8), "qscale": ((n,), torch.float32)}
    elif f.scale == "block":
        out = {"qdata": ((n, k), torch.uint8), "qscale": ((-(-n // f.group), k // f.group), torch.float32)}
    else:
        out = {"qdata": ((n, k), torch.uint8),
               "qscale": (((n,) if f.scale == "channel" else (1,)), torch.float32)}
    if perm:
        if f.kind not in ("int4", "affine"):
            raise F.FormatError(f"{f.spec}: an input permutation exists for int4 and affine (act order) only")
        out["qperm"] = ((k,), torch.int64)
    return out


def leaves_of(qw: F.QuantWeight) -> Dict[str, torch.Tensor]:
    """The parameter leaves of an imported or quantized weight (FP8 data and NVFP4 block scales as
    their uint8 bits, the NVFP4 tensor scale in the ``qzero`` slot)."""
    if qw.fmt.kind in FP4:
        out = {"qdata": qw.data, "qscale": qw.scale.view(torch.uint8)}
        if qw.fmt.kind == "nvfp4":
            out["qzero"] = qw.tensor_scale.to(torch.float32).reshape(1)
        return out
    out = {"qdata": qw.data.view(torch.uint8) if qw.fmt.kind == "fp8" else qw.data, "qscale": qw.scale}
    if qw.zero is not None:
        out["qzero"] = qw.zero
    if qw.perm is not None:
        out["qperm"] = qw.perm.to(torch.int64)
    return out


def weight_of(spec: str, data: torch.Tensor, scale: torch.Tensor, zero: Optional[torch.Tensor] = None,
              perm: Optional[torch.Tensor] = None) -> F.QuantWeight:
    """The QuantWeight behind a quantized linear's leaves (any dtype the interpreter hands over:
    the values are integers and exact float16 or float32 scales, so the casts below are exact)."""
    f = F.parse(spec)
    n = data.shape[0]
    if f.kind in FP4:
        k = 2 * data.shape[1]
        d = data.to(torch.uint8)
        s = scale.to(torch.uint8)
        if f.kind == "nvfp4":
            if zero is None:
                raise F.FormatError("nvfp4: the tensor scale (the qzero leaf) is missing")
            return F.QuantWeight(f, (n, k), d, s.view(torch.float8_e4m3fn),
                                 zero.to(torch.float32).reshape(1))
        return F.QuantWeight(f, (n, k), d, s)
    if f.kind in ("int4", "nf4"):
        k = 2 * data.shape[1]
        d = data.to(torch.uint8)
        s = scale.to(torch.float16 if f.kind == "int4" else torch.float32)
    elif f.kind in ("int8", "int8_dyn"):
        k = data.shape[1]
        d = data.to(torch.int8)
        s = scale.to(torch.float32)
    elif f.kind == "affine":
        k = data.shape[1] * 8 // f.bits
        d = data.to(torch.uint8)
        s = scale.to(torch.float32)
        z = None if zero is None else zero.to(torch.float32)
        p = None if perm is None else perm.to(torch.int64)
        return F.QuantWeight(f, (n, k), d, s, zero=z, perm=p)
    else:
        k = data.shape[1]
        dt = torch.float8_e4m3fn if f.elem == "e4m3" else torch.float8_e5m2
        d = data.to(torch.uint8).view(dt)
        s = scale.to(torch.float32)
    z = None if zero is None else zero.to(torch.uint8)
    p = None if perm is None else perm.to(torch.int64)
    return F.QuantWeight(f, (n, k), d, s, zero=z, perm=p)


def act_rule(x64: torch.Tensor, fmt: F.Format) -> torch.Tensor:
    """The run time activation quantization the kernels promise, in float64: scales amax / max
    correctly rounded to float32 (per token, or per token and 128 inputs), codes the format's
    rounding of x over that stored scale (the rule `verify.check_quantizer` holds the kernels
    to). Using float64 scales instead moved codes at rounding ties, which a region check of a
    correct block FP8 kernel counted as error (0.00208 against the 0.002 bar, 11-29)."""
    shp = x64.shape
    x2 = x64.reshape(-1, shp[-1])
    M, K = x2.shape
    if fmt.kind == "int8_dyn":
        s = F.div_f32_rn(x2.abs().amax(dim=1), 127.0).to(F64)[:, None]
        q = torch.where(s > 0, x2 / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(x2))
        return (F.round_half_even_int(q, -127, 127).to(F64) * s).reshape(shp)
    if fmt.kind == "fp8":
        codec = F.FP8[fmt.elem]
        if fmt.scale == "block":
            B = fmt.group
            s = F.div_f32_rn(x2.abs().view(M, K // B, B).amax(dim=2), codec.max_finite).to(F64)
            s = s.repeat_interleave(B, dim=1)
        else:
            s = F.div_f32_rn(x2.abs().amax(dim=1), codec.max_finite).to(F64)[:, None]
        q = torch.where(s > 0, x2 / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(x2))
        return (codec.decode(codec.encode(q)) * s).reshape(shp)
    if fmt.kind in FP4:
        # W4A4 (kernels.quant_act_fp4, verify.check_quantizer): MXFP4 E8M0 block scales from the
        # block amax exactly; NVFP4 a per call float32 tensor scale amax / (448 * 6) correctly
        # rounded, then E4M3 block scales of amax / 6 over it (the kernel's two float32 divisions
        # can land on the other side of an E4M3 midpoint, within 2^-21: the end to end check takes
        # the device's own quantized product at that boundary, Runtime.quant_boundary)
        G = fmt.group
        am = x2.abs().view(M, K // G, G).amax(dim=2)
        if fmt.kind == "nvfp4":
            ts = F.div_f32_rn(x2.abs().amax().reshape(1), 448.0 * 6.0).to(F64)
            if float(ts) > 0:
                bs = F.E4M3.decode(F.E4M3.encode(am / 6.0 / ts)) * ts
            else:
                bs = torch.zeros_like(am)
        else:
            bs = F.e8m0_decode(F.mx_scale_code(am))
        sv = bs.repeat_interleave(G, dim=1)
        q = torch.where(sv > 0, x2 / torch.where(sv > 0, sv, torch.ones_like(sv)), torch.zeros_like(x2))
        return (F.E2M1.decode(F.E2M1.encode(q)) * sv).reshape(shp)
    raise F.FormatError(f"{fmt.spec}: no native activation rule")


def reference(x: torch.Tensor, qw: F.QuantWeight, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """float64 x [..., K] @ dequant(W)^T (+ bias), activations rounded by the kernels' rule for W8A8."""
    x64 = x.to(F64)
    if qw.fmt.activations:
        x64 = act_rule(x64, qw.fmt)
    y = x64 @ qw.dequantize().to(x64.device).T
    return y if bias is None else y + bias.to(F64)


def _fp4_kernel(x2: torch.Tensor, qw: F.QuantWeight) -> bool:
    """False for an FP4 weight the FP4 kernel cannot take here: an input dim that is not a multiple
    of 128 (the activation quantizer's tile), or NVFP4 below sm_100 (kernels.NVFP4_MIN_CC). True for
    every other format."""
    if qw.fmt.kind not in FP4:
        return True
    if qw.shape[1] % 128:
        return False
    if qw.fmt.kind == "nvfp4":
        from . import kernels as Q
        return tuple(torch.cuda.get_device_capability(x2.device)) >= tuple(Q.NVFP4_MIN_CC)
    return True


class _Checked:
    """First call checks per (weight, rows, dtype), the schedule of every Truestar kernel."""

    seen: Dict[tuple, bool] = {}


def run(x: torch.Tensor, qw: F.QuantWeight, bias: Optional[torch.Tensor] = None,
        verify: bool = True) -> torch.Tensor:
    """The device implementation: the quantized kernel on CUDA for float16 and bfloat16
    activations (verdict a on the first call of each shape), else the float64 reference rounded
    once to x's dtype."""
    from . import affine as A
    from . import kernels as Q
    from . import verify as V
    n, k = qw.shape
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k)
    if x2.device.type == "mps":
        # MPS has no float64: the reference runs on host copies, rounded once, then copied back
        hb = None if bias is None else bias.cpu()
        y = reference(x2.cpu(), qw.to("cpu"), hb).to(x.dtype).to(x2.device)
        return y.reshape(*lead, n)
    if not (x2.is_cuda and x2.dtype in (torch.float16, torch.bfloat16) and Q.available()) or not _fp4_kernel(x2, qw):
        y = reference(x2, qw, bias).to(x.dtype)
        return y.reshape(*lead, n)
    x2 = x2.contiguous()
    y, act = A.quantized_matmul(x2, qw, return_act=True)
    key = (qw.data.data_ptr(), qw.scale.data_ptr(), tuple(qw.shape), x2.shape[0], x2.dtype)
    if verify and key not in _Checked.seen:
        chk = V.check_matmul(x2, qw, y, act, "quant_linear")
        if not chk.ok:
            if not chk.matmul_ok:
                chk.diagnosis = V.diagnose(qw, lambda e: A.quantized_matmul(e.to(x2.dtype), qw), x2.dtype)
            raise V.QuantKernelMismatchError(chk)
        _Checked.seen[key] = True
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.reshape(*lead, n)
