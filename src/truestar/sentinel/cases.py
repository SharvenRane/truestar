"""The op classes the sentinel probes, with the bound a correct library result must meet.

Every case builds its inputs from a seeded CPU generator in float64, rounds them to the case dtype
(the rounded values are the inputs: the reference never sees anything the library did not), runs
the op through the library under test, and compares with float64 math on the CPU.

Bounds (per element, absolute):

* GEMM, batched GEMM and row sums take integers in [-8, 8]. They are exact in float32, TF32, float16
  and bfloat16, their products are exact, and every partial sum of these shapes stays below 2**24,
  so float32 accumulation in any order (split K, tiles, trees, FMA or not) gives the exact result.
  The only error a correct library may show is the rounding of the result to the output dtype,
  ``u_out * |C|``. A dropped term, a stale tile or accumulation narrower than the float32 the
  library promises lands far above it.
* convolution takes the same integers; direct and implicit GEMM algorithms are exact on them, while
  Winograd and FFT algorithms transform the operands, so the bound keeps the dot product term
  ``gamma(K, u32) * conv(|X|, |W|)`` with ``slack`` 64, plus one output rounding.
* softmax: random inputs, ``gamma(n, u32)`` and a few float32 ulps for exp and the division,
  relative to each output, plus one output rounding.
* attention: the score error ``gamma(D, u32) * scale * (|Q| @ |K|^T)`` moves each probability by at
  most twice that relative amount; the probabilities may be rounded to the input dtype before the
  second product (flash kernels do), then ``gamma(S, u32)`` for that product; all over
  ``|P| @ |V|``, plus one output rounding.

``slack`` multiplies the bound of a case (default 2): exp and division approximations of a few
ulps and the reordering of a fused kernel stay inside it.

A result over the bound is wrong for every correct implementation under these settings (TS2501).
How far over it the planted bugs land is measured by ``truestar sentinel --planted``
(truestar.sentinel.planted; docs/SENTINEL.md has the table).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch

U32 = 2.0 ** -24
U_TF32 = 2.0 ** -11
UNIT = {torch.float32: 2.0 ** -24, torch.float16: 2.0 ** -11, torch.bfloat16: 2.0 ** -8,
        torch.float64: 2.0 ** -53}
INT_HI = 8
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def gamma(n: int, u: float) -> float:
    """The classic accumulation constant n u / (1 - n u) (any summation order)."""
    nu = n * u
    return nu / (1.0 - nu) if nu < 1.0 else float("inf")


@dataclass
class Case:
    """One probe: an op class, a shape and a dtype, run through one library.

    Args:
        name: the case id, ``<op>_<shape>_<dtype>``.
        op: the op class (gemm, bmm, conv2d, sdpa, softmax, sum).
        dtype: the dtype name.
        shape: the shape description shown in a finding.
        build: makes the float64 inputs, rounded to the dtype, from a generator.
        lib: the library call, (device, inputs in dtype on device) to the output.
        ref: float64 reference, (inputs as float64 on CPU) to the output.
        bound: (float64 inputs, float64 reference) to the per element bound before slack.
        slack: the factor on the bound.
        tf32: the case runs with TF32 allowed (bound includes TF32 input rounding).
        why: the known failure the shape class targets.
    """

    name: str
    op: str
    dtype: str
    shape: str
    build: Callable[[torch.Generator, torch.dtype], List[torch.Tensor]]
    lib: Callable[..., torch.Tensor]
    ref: Callable[..., torch.Tensor]
    bound: Callable[..., torch.Tensor]
    slack: float = 2.0
    tf32: bool = False
    why: str = ""
    extra: Dict[str, object] = field(default_factory=dict)


def _randn(g: torch.Generator, shape, dt: torch.dtype, scale: float = 1.0) -> torch.Tensor:
    return (torch.randn(shape, generator=g, dtype=torch.float64) * scale).to(dt)


def _ints(g: torch.Generator, shape, dt: torch.dtype, hi: int = INT_HI) -> torch.Tensor:
    """Integers in [-hi, hi]: exact in float32, TF32, float16 and bfloat16, products exact, and every partial
    sum of the shapes below stays under 2**24, so float32 accumulation in any order is exact."""
    return torch.randint(-hi, hi + 1, shape, generator=g, dtype=torch.int64).to(dt)


def _u_out(dt: torch.dtype) -> float:
    return UNIT[dt]


def _gemm_case(m: int, k: int, n: int, dname: str, tf32: bool = False, why: str = "") -> Case:
    dt = DTYPES[dname]

    def build(g, dt=dt):
        return [_ints(g, (m, k), dt), _ints(g, (k, n), dt)]

    def bound(a, b, c, dt=dt):
        # integer inputs (exact in TF32 too): float32 accumulation is exact, only the output rounds
        return _u_out(dt) * c.abs()

    tag = "tf32" if tf32 else dname
    return Case(f"gemm_{m}x{k}x{n}_{tag}", "gemm", dname, f"M {m} K {k} N {n}", build,
                lambda dev, a, b: a @ b, lambda a, b: a @ b, bound, tf32=tf32, why=why)


def _bmm_case(bt: int, m: int, k: int, n: int, dname: str, why: str = "") -> Case:
    dt = DTYPES[dname]

    def build(g, dt=dt):
        # the second operand is stored transposed: a strided batch, the layout a library
        # dispatches to its own kernel family
        return [_ints(g, (bt, m, k), dt), _ints(g, (bt, n, k), dt)]

    def bound(a, b, c, dt=dt):
        return _u_out(dt) * c.abs()

    return Case(f"bmm_{bt}x{m}x{k}x{n}_{dname}", "bmm", dname, f"B {bt} M {m} K {k} N {n}, B transposed",
                build, lambda dev, a, b: torch.bmm(a, b.transpose(1, 2)),
                lambda a, b: torch.bmm(a, b.transpose(1, 2)), bound, why=why)


def _conv_case(n: int, cin: int, h: int, w: int, cout: int, kk: int, stride: int, pad: int, dname: str,
               why: str = "") -> Case:
    dt = DTYPES[dname]
    conv = torch.nn.functional.conv2d

    def build(g, dt=dt):
        return [_ints(g, (n, cin, h, w), dt), _ints(g, (cout, cin, kk, kk), dt)]

    def bound(x, wt, y, dt=dt):
        mag = conv(x.abs(), wt.abs(), stride=stride, padding=pad)
        return gamma(cin * kk * kk, U32) * mag + _u_out(dt) * y.abs()

    return Case(f"conv2d_{n}x{cin}x{h}x{w}_k{kk}s{stride}_{dname}", "conv2d", dname,
                f"N {n} C {cin} H {h} W {w}, {cout} filters {kk}x{kk}, stride {stride}, pad {pad}", build,
                lambda dev, x, wt: conv(x, wt, stride=stride, padding=pad),
                lambda x, wt: conv(x, wt, stride=stride, padding=pad), bound, slack=64.0, why=why,
                extra={"stride": stride, "pad": pad})


def _sdpa_case(b: int, h: int, s: int, d: int, causal: bool, dname: str, why: str = "") -> Case:
    dt = DTYPES[dname]
    scale = d ** -0.5
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def build(g, dt=dt):
        return [_randn(g, (b, h, s, d), dt), _randn(g, (b, h, s, d), dt), _randn(g, (b, h, s, d), dt)]

    def probs(q, k):
        sc = (q @ k.transpose(-1, -2)) * scale
        if causal:
            sc = sc.masked_fill(torch.ones(s, s, dtype=torch.bool).triu(1), float("-inf"))
        return torch.softmax(sc, dim=-1)

    def ref(q, k, v):
        return probs(q, k) @ v

    def bound(q, k, v, o, dt=dt):
        p = probs(q, k)
        ds = gamma(d, U32) * scale * (q.abs() @ k.abs().transpose(-1, -2)).amax(-1, keepdim=True)
        rel = 2 * ds + 2 * max(UNIT[dt], U32) + 8 * U32 + gamma(s, U32)
        return rel * (p.abs() @ v.abs()) + _u_out(dt) * o.abs()

    tag = "causal" if causal else "full"
    return Case(f"sdpa_{b}x{h}x{s}x{d}_{tag}_{dname}", "sdpa", dname, f"B {b} H {h} S {s} D {d}, {tag}",
                build, lambda dev, q, k, v: sdpa(q, k, v, is_causal=causal), ref, bound, why=why,
                extra={"causal": causal})


def _softmax_case(rows: int, cols: int, masked: bool, dname: str, why: str = "") -> Case:
    dt = DTYPES[dname]

    def build(g, dt=dt):
        x = _randn(g, (rows, cols), dt, 4.0)
        if masked:  # every row keeps its first 3 columns; the rest is masked in a ragged pattern
            keep = torch.arange(cols).unsqueeze(0) < (3 + (torch.arange(rows).unsqueeze(1) * 37) % cols)
            x = x.masked_fill(~keep, float("-inf"))
        return [x]

    def bound(x, y, dt=dt):
        return (gamma(cols, U32) + 8 * U32) * y.abs() + _u_out(dt) * y.abs()

    tag = "masked" if masked else "dense"
    return Case(f"softmax_{rows}x{cols}_{tag}_{dname}", "softmax", dname, f"{rows} rows of {cols}, {tag}",
                build, lambda dev, x: torch.softmax(x, dim=-1), lambda x: torch.softmax(x, dim=-1), bound, why=why)


def _sum_case(rows: int, cols: int, dname: str, why: str = "") -> Case:
    dt = DTYPES[dname]

    def build(g, dt=dt):
        return [_ints(g, (rows, cols), dt)]

    def bound(x, y, dt=dt):
        return _u_out(dt) * y.abs()

    return Case(f"sum_{rows}x{cols}_{dname}", "sum", dname, f"{rows} rows of {cols}", build,
                lambda dev, x: x.sum(-1), lambda x: x.sum(-1), bound, why=why)


def torch_cases() -> List[Case]:
    """The cases run through PyTorch's own library on the device (cuBLAS, cuDNN and flash kernels on
    CUDA; hipBLASLt, MIOpen and the AOTriton kernels on ROCm; MKL or OpenBLAS and oneDNN on a CPU)."""
    tails = "K, M and N one past a tile multiple: tail handling of tiled and split K kernels"
    out: List[Case] = []
    for dn in ("float32", "float16", "bfloat16"):
        out += [
            _gemm_case(129, 1031, 127, dn, why=tails),
            _gemm_case(1, 4099, 257, dn, why="a GEMV shape (M 1): the kernels libraries switch to for decode"),
            _gemm_case(16, 8195, 48, dn, why="long K, small M N: the split K path"),
            _bmm_case(3, 65, 300, 33, dn, why="a strided batch with the second operand transposed"),
            _conv_case(2, 13, 17, 19, 31, 3, 1, 1, dn, why="odd channels and sizes, 3x3: Winograd and implicit GEMM"),
            _conv_case(2, 64, 15, 15, 40, 1, 2, 0, dn, why="1x1 stride 2: the GEMM rewrite of a convolution"),
            _sdpa_case(2, 3, 77, 64, True, dn, why="causal, S not a block multiple: the last key block mask"),
            _sdpa_case(1, 2, 129, 128, False, dn, why="D 128, S one past a block multiple"),
            _softmax_case(33, 4097, True, dn, why="ragged -inf masks and a long row: online softmax rescaling"),
            _sum_case(7, 100003, dn, why="a long row: the reduction tree and its tail"),
        ]
    out.append(_gemm_case(129, 1031, 127, "float32", tf32=True,
                          why="TF32 on: the rounding of both inputs is in the bound, nothing more"))
    return out


CASES: List[Case] = torch_cases()
BY_NAME: Dict[str, Case] = {c.name: c for c in CASES}


def select(names: Optional[List[str]] = None, ops: Optional[List[str]] = None,
           dtypes: Optional[List[str]] = None) -> List[Case]:
    """The cases with these names, op classes and dtypes (None keeps all)."""
    out = []
    for c in CASES:
        if names and c.name not in names:
            continue
        if ops and c.op not in ops:
            continue
        if dtypes and c.dtype not in dtypes and not (c.tf32 and "tf32" in dtypes):
            continue
        out.append(c)
    if names:
        missing = sorted(set(names) - {c.name for c in out})
        if missing:
            raise KeyError(f"no such sentinel case: {', '.join(missing)}")
    return out


def shapes_text() -> List[Tuple[str, str, str]]:
    """(name, shape, why) of every case, for --list."""
    return [(c.name, c.shape, c.why) for c in CASES]
