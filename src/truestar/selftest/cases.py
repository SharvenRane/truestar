"""The selftest cases: small native programs whose results are a contract (docs/SEMANTICS.md).

Every case builds its inputs from integers (``_ints``), never from a library random generator, so
the inputs have the same bits on every machine and every torch version. Each case names the rules
of docs/SEMANTICS.md it exercises and its tier:

* ``exact``: the compiled result's bits are part of the contract (correctly rounded arithmetic,
  sums in float64 and contractions in float32 fused multiply adds, each in a fixed index order,
  integer and ordering results, counter based random bits). The SHA256 must equal the one shipped
  in ``expected.json`` on every machine.
* ``bounded``: the result goes through exp, tanh or erf (on the CPU Truestar's own functions of
  kernel/cpu_math.py). It must be within ``bound`` of the float64 reference; its SHA256 is recorded
  and a difference from the shipped one is reported (TS2103), not failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Tuple

import torch

from .. import ops
from ..frontend.types import Tensor

MASK64 = (1 << 64) - 1


def _splitmix(seed: int):
    s = seed & MASK64
    while True:
        s = (s + 0x9E3779B97F4A7C15) & MASK64
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        yield z ^ (z >> 31)


def _ints(n: int, seed: int, lo: int, hi: int) -> List[int]:
    g = _splitmix(seed)
    return [lo + next(g) % (hi - lo) for _ in range(n)]


def values(shape: Tuple[int, ...], seed: int, scale_bits: int = 12, span: int = 1 << 13) -> torch.Tensor:
    """float32 values k / 2**scale_bits with integer k in [-span, span): exact in float32 on every machine."""
    n = 1
    for d in shape:
        n *= d
    ks = _ints(n, seed, -span, span)
    return (torch.tensor(ks, dtype=torch.float64) / float(1 << scale_bits)).to(torch.float32).reshape(shape)


def spread(n: int, seed: int) -> torch.Tensor:
    """n float32 values with exponents from 2**-60 to 2**60 and both signs (maximum exponent spread)."""
    ks = _ints(n, seed, 1, 1 << 20)
    es = _ints(n, seed + 1, -60, 61)
    sg = _ints(n, seed + 2, 0, 2)
    vals = [(-1.0 if s else 1.0) * k * 2.0 ** (e - 20) for k, e, s in zip(ks, es, sg)]
    return torch.tensor(vals, dtype=torch.float64).to(torch.float32)


# ----------------------------------------------------------------------------- programs


def arith(x: Tensor[8, 64], y: Tensor[8, 64]):
    """add, sub, mul, div and sqrt in one fused elementwise expression."""
    return x * y + x / (ops.abs(y) + 1.0) - ops.sqrt(ops.abs(x))


def row_sum(x: Tensor[4, 1024]):
    """The sum of each row."""
    return ops.sum(x, dim=-1)


def contraction(a: Tensor[16, 96], b: Tensor[96, 24], c: Tensor[24]):
    """A linear layer: a @ b + c with b given as [in, out]."""
    return ops.linear(a, ops.transpose(b, 0, 1), c)


def norms(x: Tensor[6, 48], w: Tensor[48], b: Tensor[48]):
    """layer_norm and rms_norm over the last dim."""
    return ops.layer_norm(x, (48,), w, b, eps=1e-5), ops.rms_norm(x, (48,), w, eps=1e-6)


def transcendental(x: Tensor[8, 64]):
    """softmax, gelu, tanh and log_softmax of x."""
    return ops.softmax(x, dim=-1), ops.gelu(x), ops.tanh(x), ops.log_softmax(x, dim=-1)


def ordering(x: Tensor[6, 40]):
    """sort, topk, argmax and argmin along the last dim."""
    v, i = ops.sort(x, dim=-1)
    tv, ti = ops.topk(x, 5, dim=-1)
    return v, i, tv, ti, ops.argmax(x, dim=-1), ops.argmin(x, dim=-1)


def casts(x: Tensor[4, 256]):
    """x cast to float16, bfloat16 and int32."""
    return ops.cast(x, "f16"), ops.cast(x, "bf16"), ops.cast(x, "i32")


@dataclass
class Case:
    """One selftest case: a native function, its integer built inputs, its tier and bound."""

    name: str
    tier: str
    rules: Tuple[str, ...]
    fn: Callable
    make_inputs: Callable[[], Tuple[torch.Tensor, ...]]
    bound: float = 0.0          # largest allowed |compiled - float64| / max(1, |float64|), float outputs
    note: str = ""
    devices: Tuple[str, ...] = field(default=("cpu", "cuda"))


def _ties():
    # integer valued rows with many ties, so the tie rules (stable sort, first index) decide
    ks = _ints(6 * 40, 7, -4, 5)
    return (torch.tensor(ks, dtype=torch.float32).reshape(6, 40),)


def _cast_inputs():
    # halfway cases for float16 and bfloat16 rounding, values beyond float16 range, and fractions for i32
    base = values((4, 256), 11, scale_bits=8, span=1 << 20)
    edge = torch.tensor([65504.0, 65520.0, 65519.996, -65520.0, 1 + 2 ** -11, 1 + 3 * 2 ** -11,
                         2.5, -2.5, 1 + 2 ** -8, 1 + 3 * 2 ** -8, 0.5, -0.5], dtype=torch.float32)
    base[0, :edge.numel()] = edge
    return (base,)


CASES: List[Case] = [
    Case("arith", "exact", ("SEM-PYOP-1", "SEM-ELEM-5", "SEM-SQRT-1", "SEM-GEN-7"), arith, lambda: (values((8, 64), 1), values((8, 64), 2)), bound=1e-6,
         note="add, sub, mul, div and sqrt are correctly rounded"),
    Case("row_sum_spread", "exact", ("SEM-SUM-3", "SEM-SUM-4"), row_sum, lambda: (spread(4 * 1024, 3).reshape(4, 1024),), bound=2e-7,
         note="a sum over terms from 2**-60 to 2**60: float64 accumulation in index order, one rounding",
         devices=("cpu",)),  # SEM-SUM-3 and SEM-SUM-4 are CPU rules: a float32 CUDA kernel sums a row as a float32 tree
    Case("linear", "exact", ("SEM-LINEAR-4", "SEM-MATMUL-5"), contraction,
         lambda: (values((16, 96), 4), values((96, 24), 5), values((24,), 6)), bound=1e-5,
         note="a contraction with a bias: a fixed K order, one float32 fused multiply add per product on the CPU (TRUESTAR_CPU_ACC)"),
    Case("norms", "exact", ("SEM-LAYER_NORM-3", "SEM-RMS_NORM-3"), norms,
         lambda: (values((6, 48), 8), values((48,), 9), values((48,), 10)), bound=1e-5,
         note="layer norm and rms norm: sums, division and square root only"),
    Case("transcendental", "bounded", ("SEM-ELEM-9", "SEM-SOFTMAX-3", "SEM-GELU-1", "SEM-TANH-1",
                                          "SEM-LOG_SOFTMAX-2"), transcendental, lambda: (values((8, 64), 12, scale_bits=10),),
         bound=1e-5, note="exp, erf and tanh (on the CPU Truestar's own cpu_math functions)"),
    Case("ordering_ties", "exact", ("SEM-SORT-2", "SEM-TOPK-2", "SEM-ARGMAX-2"), ordering, _ties, bound=0.0,
         note="stable sort, topk and argmax / argmin on rows full of ties"),
    Case("casts", "exact", ("SEM-CAST-2", "SEM-CAST-5"), casts, _cast_inputs, bound=0.0,
         note="round to nearest even into float16 and bfloat16, truncation toward zero into int32"),
]
