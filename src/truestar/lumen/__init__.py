"""Lumen: Truestar's own kernel language and PTX backend (docs/LUMEN.md).

Stage E0 (core): typed scalar types with exact decoders (types.py), reduction trees as values
(trees.py), typed MMA accumulation semantics with the per arch honors table (mma.py), the tile IR
with explicit rounding points and FMA contraction (tile.py), the bit exact CPU spec emulator and
the float64 reference (spec.py).

Stage E1 (PTX backend, the go / no go gate): kernel IR tile kernels compiled straight to PTX
(ptx.py), JIT loaded through the CUDA driver (driver.py), every compile checked by the
translation validator (validate.py). Opt in: TRUESTAR_LUMEN=1 or lumen.compile(kernel).

Stage E2 (contraction): lumen.matmul(a, b), an mma.sync / ldmatrix / cp.async GEMM for float16
and bfloat16 with float32 accumulation in a declared, config independent order (gemm.ORDER),
checked per compile by gemm_validate.py. Opt in only (explicit calls).

Float32 contractions (gemm_f32.py): a strict IEEE SGEMM (sequential fma.rn.f32 chain), a TF32
GEMM (mma.sync m16n8k8, only when named) and a declared bias / residual / relu epilogue, checked
by gemm_validate.check32. Opt in: explicit calls, or the contraction library route under
TRUESTAR_LUMEN=1.
"""

from .errors import CODES, LumenError, Unsupported, ValidationError, DriverError
from . import trees, types, mma
from .tile import Program, lower_tile
from .spec import emulate, reference, fma32
from .backend import LumenKernel, Routed, compile, enabled, route
from . import gemm, gemm_f32
from . import launch_digests as _launch_digests

_launch_digests.install()     # kernel binary digests for check receipts, outside the proof sources


def matmul(a, b, *args, **kwargs):
    """C = A @ B on Lumen's own GEMM kernels, by operand dtype: float16 / bfloat16 on the
    tensor cores (gemm.matmul); float32 as the strict IEEE SGEMM, or TF32 only with
    precision="tf32", with an optional bias / residual / relu epilogue (gemm_f32.matmul).

    Args:
        a: A [M, K], a CUDA tensor.
        b: B [K, N] (or [N, K] with ``b_layout="nk"``), a CUDA tensor.
        *args: further positional arguments of ``gemm.matmul`` or ``gemm_f32.matmul``.
        **kwargs: keyword arguments of the same function (``b_layout``, ``out_dtype``, ``precision``,
            ``bias``, ``residual``, ``relu``, ``config``, ``out``, ``validate``, ...).
    """
    if str(getattr(a, "dtype", "")) == "torch.float32":
        return gemm_f32.matmul(a, b, *args, **kwargs)
    return gemm.matmul(a, b, *args, **kwargs)


__all__ = ["CODES", "LumenError", "Unsupported", "ValidationError", "DriverError", "trees", "types",
           "mma", "Program", "lower_tile", "emulate", "reference", "fma32", "LumenKernel",
           "compile", "enabled", "Routed", "route", "gemm", "gemm_f32", "matmul"]
