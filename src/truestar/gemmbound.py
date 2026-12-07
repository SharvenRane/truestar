"""A rigorous per call enclosure of a float32 GEMM's rounding error from one |A||B| GEMM.

Author: Sharven Rane, 2026-12-05. Plan 0.4 insert 16a (docs/ROUNDING_MODEL.md, "Per call GEMM
enclosure"). The idea of bounding a product's rounding error with one more product of absolute
values in the same working precision is Rump's (JCAM 2012); the bound below is derived here for
the two accumulation models Truestar states, with underflow included.

Opt in: nothing in Truestar calls it. ``enclose_matmul(a, b, c_hat)`` returns, per element, a
radius r with |c_hat - (a @ b + bias)| <= r for the exact real product, whenever c_hat was computed
under the named ``model``. The only extra work is one GEMM, fl(|A| |B| (+ |bias|)), in float32 on
a's device: no float64 product, so the cost is that of the call it bounds.

Models and the bound (u = 2**-24, eta = 2**-149 the smallest float32 subnormal, n the number of
rounded additions an entry can pass through: K, plus one with a bias, P = |A| |B| (+ |bias|) exact,
P_hat = fl(P) computed in float32):

* ``any_order_float32``: every entry a float32 sum of float32 products (each product rounded or
  fused into its add) in any order or tree (blocked, split K, a GPU's), no Strassen like algorithm,
  no TF32 or lower precision products, no overflow. The standard model with gradual underflow,
  fl(x op y) = (x op y)(1 + d) + e, |d| <= u, |e| <= eta / 2, e = 0 for additions, gives
  |c_hat - C| <= gamma_n P + (1 + gamma_n) K eta / 2. P is not known, but P_hat is a float32 sum of
  nonnegative terms, so P_hat >= (1 - u)**n P - K eta / 2 >= (1 - n u) P - K eta / 2, that is
  P <= (P_hat + K eta / 2) / (1 - n u). So

      r = gamma_n (P_hat + K eta / 2) / (1 - n u) + (1 + gamma_n) K eta / 2,   gamma_n = n u / (1 - n u).

* ``cpu_executor_float32``: Truestar's CPU executor under its default contract (0.3.1,
  TRUESTAR_CPU_ACC=float32; docs/ROUNDING_MODEL.md): one float32 accumulator from +0, one fused
  multiply add per product in k order (one rounding per product, an fma result that is subnormal
  rounds with an absolute error of at most eta / 2), a bias added to the float32 sum with one more
  rounding. That is an ``any_order_float32`` sum with n = K (+ 1 with a bias) roundings, so its
  radius is the one above.

* ``cpu_executor_float64``: Truestar's CPU executor under TRUESTAR_CPU_ACC=float64, the 0.3.0
  contract: exact products of the float32 operands, a binary64 accumulator (at most n roundings
  with unit 2**-53, no underflow possible: float32 products are far above binary64's range limit),
  one rounding to float32 at the store, |c_hat - S| <= u |c_hat| + eta / 2. So

      r = gamma_n(2**-53) (P_hat + K eta / 2) / (1 - n u) + u |c_hat| + eta / 2.

* ``cpu_executor``: the contract in force in this process (kernel/cpu_backend.acc_mode, read at
  the call): ``cpu_executor_float32`` by default, ``cpu_executor_float64`` under
  TRUESTAR_CPU_ACC=float64. Name the contract when c_hat came from another process.

The radius is evaluated in float64 from float32 data: four roundings to nearest of positive values,
each relative at most 2**-53, are covered by one final factor (1 + 2**-49). Infinite or NaN P_hat or
c_hat give an infinite or NaN radius; n u >= 1/2 gives an infinite radius (no bound claimed).

This is a bound under a stated model, not a certificate of the implementation: if c_hat came from
TF32 products, a Strassen like GEMM or a different precision, the model does not hold and nor does
the bound. The |A||B| GEMM itself is run with float32 matmul precision "highest" (TF32 off) and is
then covered by the same any order argument.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

import torch

MODELS = ("any_order_float32", "cpu_executor", "cpu_executor_float32", "cpu_executor_float64")
U32 = Fraction(1, 2 ** 24)
U64 = Fraction(1, 2 ** 53)
ETA = Fraction(1, 2 ** 149)
SAFETY = 1.0 + 2.0 ** -49       # covers the float64 evaluation of the radius (see the docstring)


def _up(q: Fraction) -> float:
    """The smallest float64 >= q (q >= 0, finite)."""
    f = float(q)
    return f if Fraction(f) >= q else math.nextafter(f, math.inf)


@dataclass
class GemmEnclosure:
    """Per element: |c_hat - exact| <= radius, so exact lies in [lo, hi] (float64 tensors)."""
    radius: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    p_hat: torch.Tensor          # fl(|A||B| (+ |bias|)) in float32, the one extra GEMM
    n: int
    model: str

    def contains(self, exact: torch.Tensor) -> torch.Tensor:
        """Boolean mask: exact (float64) lies in [lo, hi]."""
        return (self.lo <= exact) & (exact <= self.hi)


@contextmanager
def _highest_precision():
    """float32 matmul with float32 products (no TF32, no bfloat16 passes) for the |A||B| GEMM."""
    # the per backend API only: mixing it with the legacy one makes torch refuse to report the
    # global precision afterwards; saving and restoring its strings leaves the state as it was
    knobs = [m for m in (getattr(torch.backends.cuda, "matmul", None),
                         getattr(getattr(torch.backends, "mkldnn", None), "matmul", None))
             if m is not None and hasattr(m, "fp32_precision")]
    if not knobs:                                    # an older torch: the legacy global switch
        prec = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(prec)
        return
    saved = [m.fp32_precision for m in knobs]
    try:
        for m in knobs:
            m.fp32_precision = "ieee"
        yield
    finally:
        for m, s in zip(knobs, saved):
            m.fp32_precision = s


def resolve(model: str) -> str:
    """The model whose radius ``model`` takes: ``cpu_executor`` is the CPU contract in force
    (kernel/cpu_backend.acc_mode), ``cpu_executor_float32`` the any order float32 radius."""
    if model not in MODELS:
        raise ValueError(f"TS023: model {model!r}: one of {', '.join(MODELS)}")
    if model == "cpu_executor":
        from .kernel import cpu_backend
        model = "cpu_executor_" + cpu_backend.acc_mode()
    return "any_order_float32" if model == "cpu_executor_float32" else model


def constants(K: int, model: str = "any_order_float32", bias: bool = False):
    """(n, c1, c0): the radius is (c1 (P_hat + K eta / 2) + c0 [+ u |c_hat|]) (1 + 2**-49), with c1
    and c0 rounded up to float64. None for c1 when n u >= 1/2 (no bound claimed)."""
    model = resolve(model)
    n = int(K) + (1 if bias else 0)
    if n * U32 >= Fraction(1, 2):
        return n, None, None
    unit = U32 if model == "any_order_float32" else U64
    g = n * unit / (1 - n * unit)
    c1 = g / (1 - n * U32)
    c0 = (1 + g) * K * ETA / 2 if model == "any_order_float32" else ETA / 2
    return n, _up(c1), _up(c0)


def enclose_matmul(a: torch.Tensor, b: torch.Tensor, c_hat: torch.Tensor, bias: Optional[torch.Tensor] = None,
                   model: str = "any_order_float32") -> GemmEnclosure:
    """A rigorous elementwise enclosure of the exact a @ b (+ bias) around c_hat, under ``model``.

    a (..., M, K) and b (..., K, N) in float32, float16 or bfloat16 (the latter two widen to float32
    exactly; their products are exact in float32, so the any order model covers a float32
    accumulating half precision GEMM); c_hat the computed product, any float dtype. One extra GEMM
    on a's device."""
    for t in (a, b) + ((bias,) if bias is not None else ()):
        if t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"TS023: enclose_matmul takes float32, float16 or bfloat16 operands, not {t.dtype}")
    K = a.shape[-1]
    n, c1, c0 = constants(K, model, bias is not None)
    form = resolve(model)
    if model == "cpu_executor":           # the enclosure names the contract it was taken under
        from .kernel import cpu_backend
        model = "cpu_executor_" + cpu_backend.acc_mode()
    with torch.no_grad(), _highest_precision():
        p = a.float().abs() @ b.float().abs()
        if bias is not None:
            p = p + bias.float().abs()
    p64 = p.double()
    c64 = c_hat.detach().to(device=p.device, dtype=torch.float64)
    if c1 is None:
        r = torch.full_like(p64, math.inf)
    else:
        r = c1 * (p64 + float(K * ETA / 2)) + c0
        if form == "cpu_executor_float64":
            r = r + float(U32) * c64.abs()
        r = r * SAFETY
    r = torch.where(torch.isinf(c64), math.inf, r)          # an overflowed entry: no bound claimed
    r = torch.where(torch.isnan(c64), c64, r)
    lo = torch.nextafter(c64 - r, torch.full_like(c64, -math.inf))
    hi = torch.nextafter(c64 + r, torch.full_like(c64, math.inf))
    return GemmEnclosure(r, lo, hi, p, n, model)
