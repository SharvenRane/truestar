"""FP4 training linear layers (NVFP4 and MXFP4) with a derived error bar, on hardware that exists today.

``FP4TrainLinear`` runs the three GEMMs of a linear layer's training step on block scaled 4 bit
operands, following the NVFP4 pretraining recipe (docs/FP4_TRAINING.md has the sources):

| GEMM | left operand | right operand | rounding |
|---|---|---|---|
| forward y = x W^T | x, 1 x G blocks along K | W, G x G tiles (2D) | nearest even |
| input gradient dX = dY W | dY, 1 x G blocks along N | W^T: the forward's own codes and scales | dY keyed stochastic |
| weight gradient dW = dY^T X | dY^T after the Hadamard rotation, 1 x G along M | X^T after the rotation, 1 x G along M | dY keyed stochastic, X nearest |

Formats (``RECIPES``): ``nvfp4`` (E2M1 elements, E4M3 scale per block of 16, one float32 tensor
scale amax / (6 * 448)), ``mxfp4`` (E2M1, E8M0 scale 2^(floor(log2 amax) - 2) per block of 32,
OCP MX v1.0) and ``fp8e`` (E4M3 elements, float32 scale amax / 448 per block of 32: the same
recipe with an 8 bit element, for a like for like comparison on any device).

Weights use G x G tiles: every 1 x G block of W and of W^T carries its tile's scale, so the input
gradient multiplies by exactly the weight the forward used (``transpose_mismatches`` is 0; with
``w2d=False`` the weight is requantized along N for the input gradient and the count is the number
of weight values the two passes disagree on).

The optional Hadamard rotation (``hadamard=16``) multiplies the token dimension of both weight
gradient operands, in chunks of 16, by H16 D: H16 the Sylvester matrix of +1 and -1 entries and D a
diagonal of signs drawn from Truestar's keyed generator (one sign vector per seed, shared by every
layer). (H16 D)^T (H16 D) = 16 I, so dW = (H D dY)^T (H D X) / 16 exactly; the butterfly runs in
float64 elementwise operations, the same bits on every device.

Compute is emulated: operands are decoded exactly, each block's partial dot product of element
values is exact in float64 (FP4 products are multiples of 1/4 at most 36, E4M3 products need at
most 41 bits over a block of 32), each partial is multiplied by its two block scales and the
partials are added in a fixed order. Every step is bitwise reproducible and, for the FP4 formats,
the same bits on the CPU and on CUDA. Real FP4 tensor core speed needs sm_100 (Blackwell data
center parts); the RTX 5060 and 5070 Ti (sm_120) and the CPU run this emulation.

Verification, on the first step of every new (M, N, K, recipe), per GEMM:

* element bar: every element of both operands within its own largest error r of its source
  (rigorous, independent of K);
* quantizer: the stochastic rounding codes of a sample of every gradient operand against the
  keyed definition in exact rationals (``sround.round_python``), and the transposed weight against
  the forward's codes;
* kernel bar: the emulated GEMM against the float64 product of the operands it decoded,
  |y - ref_q| <= uo (|ref_q| + (g_(nb+1) + g_K) S') + (g_(nb+1) + g_K) S' + floor_out, S' = S / (1 - g_K),
  uo the output conversion (2^-24 for float32, u_out + 2^-24 for 16 bit outputs through float32),
  g_(nb+1) the emulation (one scale multiply per block, nb - 1 adds, one tensor scale multiply), g_K
  the float64 reference; every term derived, no other factor (emulation_bound);
* format bar (the derived error bar), against the float64 product of the unquantized operands
  (``format_bound``): from each element's step between its two format neighbours and its block
  scale,

      |y - ref| <= LAMBDA / 2 * sqrt(sum_{k, A stochastic} (w^A_k b_k)^2 + sum_{k, B stochastic} (a_k w^B_k)^2)
                   + sum_{k, A nearest} w^A_k |b_k| / 2 + sum_{k, B nearest} |a_k| w^B_k / 2
                   + sum_k (d^A_k |b_k| + |a_k| d^B_k + r^A_k r^B_k) + kernel terms,

  w the step (zero for exact and saturated elements), d the deterministic part (saturation, a
  block scale of zero, the float32 quotient of stochastic rounding), r the largest error of an
  element (d + its distance to the nearest format value for nearest, d + w stochastic). The square root term is Hoeffding's inequality
  for independent bounded zero mean errors, used for the keyed stochastic operands only (there the
  errors are independent by construction); LAMBDA 8 leaves 2 exp(-32) per output. A nearest rounded
  operand is deterministic (a repeated quotient errs the same way every time), so its term is the
  rigorous sum of e |b|, e each element's exact distance to the nearest format value (computed from
  x, the table and the block scale). The bar is the smaller of that and the rigorous worst case
  (every error aligned: e = w for stochastic elements), reported as ``worst_ratio``.

A failure raises ``FP4TrainCheckError`` naming the GEMM and the bar. Later steps run unchecked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from .. import rng
from . import sround
from .formats import E2M1, E4M3, F64, Codec, FormatError, div_f32_rn, e8m0_decode, mx_scale_code

LAMBDA = 8.0
U32 = 2.0 ** -24
U64 = 2.0 ** -53
U_OUT = {torch.float16: 2.0 ** -11, torch.bfloat16: 2.0 ** -8, torch.float32: 2.0 ** -24}
FLOOR_OUT = {torch.float16: 2.0 ** -25, torch.bfloat16: 2.0 ** -134, torch.float32: 2.0 ** -150}
SR_BIAS = 2.0 ** -32          # keyed SR: |E[round(x)] - x| < 2^-32 of one step (quant/sround.py)
SR_SAMPLE = 2048              # gradient elements per operand checked against the exact definition


@dataclass(frozen=True)
class Recipe:
    """A block scaled element format as the training linear uses it."""

    name: str
    codec: Codec
    block: int
    scale: str                # "e4m3x" (E4M3 times a float32 tensor scale), "e8m0", "f32"


RECIPES: Dict[str, Recipe] = {
    "nvfp4": Recipe("nvfp4", E2M1, 16, "e4m3x"),
    "mxfp4": Recipe("mxfp4", E2M1, 32, "e8m0"),
    "fp8e": Recipe("fp8e", E4M3, 32, "f32"),
}


def recipe(name) -> Recipe:
    """The FP4 training recipe by name; a ``Recipe`` passes through.

    Args:
        name: the recipe name or a ``Recipe``.

    Returns:
        The recipe.

    Raises:
        FormatError: for an unknown name.
    """
    if isinstance(name, Recipe):
        return name
    key = str(name).strip().lower()
    if key not in RECIPES:
        raise FormatError(f"unknown FP4 training recipe {name!r}; known: {', '.join(RECIPES)}")
    return RECIPES[key]


class FP4TrainCheckError(AssertionError):
    """A first step check of the FP4 training linear failed (quantizer, kernel or format bar)."""

    def __init__(self, gemm: str, bar: str, ratio: float, detail: str = ""):
        self.gemm, self.bar, self.ratio = gemm, bar, ratio
        self.code = {"quantizer": "TS1006", "weight transpose": "TS1043"}.get(bar, "TS1042")
        super().__init__(f"fp4 train {gemm}: the {bar} check failed (ratio {ratio:.3g}, over 1 is a "
                         f"failure){': ' + detail if detail else ''}")


# ----------------------------------------------------------------------------- quantized operand


@dataclass
class Operand:
    """A [R, C] operand quantized in blocks along C: element codes, one scale value per (row,
    block) as float64 (for e4m3x the E4M3 value, the tensor scale kept apart), the source values
    the codes were rounded from (float64 [R, C]) and how they were rounded."""

    rc: Recipe
    codes: torch.Tensor           # int64 [R, C]
    bscale: torch.Tensor          # float64 [R, C / G]
    tscale: float                 # float32 tensor scale (e4m3x), else 1.0
    src: torch.Tensor             # float64 [R, C], the values that were quantized
    stochastic: bool
    key: Tuple = ()               # (key, site, step) for stochastic rounding
    exp: Optional[torch.Tensor] = None   # int64 [R, C]: e8m0 stochastic rounding of x / 2^exp

    def scales(self) -> torch.Tensor:
        """Per element scale, float64 [R, C], exact."""
        return self.bscale.repeat_interleave(self.rc.block, dim=1) * self.tscale

    def dequantize(self) -> torch.Tensor:
        """The operand's values: codes decoded and multiplied by their scales.

        Returns:
            The tensor.
        """
        return self.rc.codec.decode(self.codes) * self.scales()

    def transpose_tiles(self) -> "Operand":
        """The transposed operand of a G x G tiled quantization: the same codes and tile scales."""
        G = self.rc.block
        R, C = self.codes.shape
        tiles = self.bscale[::G]                                   # [R / G, C / G]
        bs = tiles.t().repeat_interleave(G, dim=0).contiguous()    # [C, R / G]
        return Operand(self.rc, self.codes.t().contiguous(), bs, self.tscale, self.src.t().contiguous(),
                       self.stochastic, self.key)


def _blocks_amax(x: torch.Tensor, G: int, tile: bool) -> torch.Tensor:
    R, C = x.shape
    if tile:
        a = x.abs().view(R // G, G, C // G, G).amax(dim=(1, 3))
        return a.repeat_interleave(G, dim=0)
    return x.abs().view(R, C // G, G).amax(dim=2)


def quantize(x: torch.Tensor, rc, tile: bool = False, stochastic: bool = False, key: int = 0,
             site: str = "fp4train", step: int = 0) -> Operand:
    """Quantize a float tensor [R, C] (float32 or narrower values) in blocks of G along C (or G x G
    tiles), round to nearest even or keyed stochastic rounding. The rule, in float64:

    * e4m3x: tensor scale t = fl32(amax / (448 * max_elem)); block code E4M3(amax_b / max_elem / t);
      element code of x / (E4M3 value * t);
    * e8m0: block scale 2^(floor(log2 amax_b) - emax), element code of x / 2^e (exact);
    * f32: block scale fl32(amax_b / max_elem), element code of x / s.

    Stochastic rounding of a quotient by a scale that is not a power of two rounds the float32
    quotient fl32(fl64(x / s)) with the keyed rule; with a power of two scale it rounds x / 2^e
    exactly (``sround``)."""
    rc = recipe(rc)
    if x.dim() != 2:
        raise FormatError(f"fp4 train operands are 2D, got {tuple(x.shape)}")
    R, C = x.shape
    G = rc.block
    if C % G or (tile and R % G):
        raise FormatError(f"{rc.name}: shape {tuple(x.shape)} is not a multiple of the {G} block "
                          f"{'tile' if tile else 'along the last dim'}")
    if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise FormatError(f"{rc.name}: quantize takes float32, bfloat16 or float16, got {x.dtype}")
    x32 = x.detach().to(torch.float32)
    if not bool(torch.isfinite(x32).all()):
        raise FormatError(f"{rc.name}: NaN or Inf in a training operand")
    x64 = x32.to(F64)
    am = _blocks_amax(x64, G, tile)
    mx = rc.codec.max_finite
    ts = 1.0
    if rc.scale == "e4m3x":
        t = float((x64.abs().amax() / (E4M3.max_finite * mx)).to(torch.float32))
        ts = t
        if t > 0:
            bs = E4M3.decode(E4M3.encode(am / mx / t))
        else:
            bs = torch.zeros_like(am)
        exp = None
    elif rc.scale == "e8m0":
        code = mx_scale_code(am)
        bs = e8m0_decode(code)
        bs = torch.where(am > 0, bs, torch.zeros_like(bs))        # an all zero block: codes 0
        exp = code - 127
    else:
        bs = div_f32_rn(am, mx).to(F64)
        exp = None
    s = bs.repeat_interleave(G, dim=1) * ts
    pos = s > 0
    if not stochastic:
        q = torch.where(pos, x64 / torch.where(pos, s, torch.ones_like(s)), torch.zeros_like(x64))
        codes = rc.codec.encode(q)
        return Operand(rc, codes, bs, ts, x64, False)
    if exp is not None:
        e = exp.repeat_interleave(G, dim=1)
        codes = sround.round_codes(x32, rc.codec, key, site, step, scale_exp=e)
        codes = torch.where(pos, codes, torch.zeros_like(codes))
        return Operand(rc, codes, bs, ts, x64, True, (key, site, step), e)
    else:
        q = torch.where(pos, x64 / torch.where(pos, s, torch.ones_like(s)), torch.zeros_like(x64))
        codes = sround.round_codes(q.to(torch.float32), rc.codec, key, site, step)
    codes = torch.where(pos, codes, torch.zeros_like(codes))
    return Operand(rc, codes, bs, ts, x64, True, (key, site, step))


# ----------------------------------------------------------------------------- emulated GEMM


def gemm(a: Operand, b: Operand, out_dtype=torch.float32) -> torch.Tensor:
    """A B^T for operands blocked along the shared last dim: exact block partials in float64,
    times both block scales, added block by block in order, times the tensor scales, rounded once
    to float64 and then to out_dtype."""
    G = a.rc.block
    M, K = a.codes.shape
    N = b.codes.shape[0]
    nb = K // G
    ea = a.rc.codec.decode(a.codes).view(M, nb, G)
    eb = b.rc.codec.decode(b.codes).view(N, nb, G)
    P = torch.einsum("mbg,nbg->mnb", ea, eb)                     # exact (module docstring)
    acc = torch.zeros((M, N), dtype=F64, device=a.codes.device)
    for j in range(nb):
        acc = acc + P[:, :, j] * (a.bscale[:, j][:, None] * b.bscale[:, j][None, :])
    t = a.tscale * b.tscale                                       # two float32 values: exact
    if t != 1.0:
        acc = acc * t
    return acc.to(out_dtype)


# ----------------------------------------------------------------------------- the error bars


def _steps(op: Operand):
    """Per element (w, d, r, e), float64 [R, C]: w the step between the two format neighbours of
    the quotient times the scale (zero where the value is exact or saturated); e the rounding error
    the rule allows, the step w for keyed stochastic rounding, and for nearest rounding the exact
    distance to the nearest format value (deterministic, computed from x, the format table and the
    block scale, never from the quantizer's codes); d the deterministic rest (saturation, a zero
    block scale, the quotient's own rounding); r = d + e the largest error of the element."""
    c = op.rc.codec
    s = op.scales()
    x = op.src
    pos = s > 0
    q = torch.where(pos, x.abs() / torch.where(pos, s, torch.ones_like(s)), torch.zeros_like(x))
    q_exact = q
    if op.stochastic and op.rc.scale != "e8m0":
        q = q.to(torch.float32).to(F64)          # the float32 quotient the keyed rounding read
    half = 1 << (c.bits - 1)
    mags = c.table(x.device)[:half]
    mags = mags[torch.isfinite(mags)]
    hi = torch.searchsorted(mags, q.contiguous()).clamp(max=mags.numel() - 1)
    lo = (hi - 1).clamp(min=0)
    exact = mags[hi] == q
    sat = q >= c.max_finite
    w = torch.where(exact | sat, torch.zeros_like(q), (mags[hi] - mags[lo]) * s)
    d = torch.where(sat, (q - c.max_finite) * s, torch.zeros_like(q))
    d = torch.where(pos, d, x.abs())                              # scale zero: the value is lost
    if op.rc.scale != "e8m0":
        # q = fl64(|x| / s): one rounding, |q - |x| / s| <= u64 |x| / s, so u64 |x| on the value
        d = d + U64 * x.abs()
    if op.stochastic and op.rc.scale != "e8m0":
        d = d + (q - q_exact).abs() * s                           # the float32 quotient it rounds
    if op.stochastic:
        e = w
    else:
        dist = torch.minimum(q - mags[lo], mags[hi] - q).clamp(min=0) * s
        e = torch.where(exact | sat | ~pos, torch.zeros_like(q), dist)
    return w, d, d + e, e


def _gamma(n: int, u: float = U64) -> float:
    return n * u / (1 - n * u)


def _u_out(out_dtype) -> float:
    """Unit roundoff of the final conversion from float64: one rounding to float32, or for a 16 bit
    output a rounding to float32 and then to the 16 bit type: torch converts float64 through float
    (1 + 2^-8 + 2^-30 becomes 1.0 in bfloat16, measured on torch 2.11 CPU 11-30)."""
    return U_OUT[out_dtype] + (U32 if out_dtype in (torch.float16, torch.bfloat16) else 0.0)


def emulation_bound(a: Operand, yq: torch.Tensor, S: torch.Tensor, out_dtype) -> torch.Tensor:
    """|y - A_q B_q^T| for the emulated GEMM, A_q B_q^T exact, from the computed yq and S (float64
    matmuls of the decoded operands over K, each within gamma_K of exact). Each block partial is exact;
    multiplying it by the block scales rounds once (the scale product is exact), the nb partials take
    nb - 1 additions and the tensor scales one multiply: gamma_(nb+1) S. Then one conversion uo:

        |y - exact| <= uo (|yq| + (g_(nb+1) + g_K) S') + g_(nb+1) S' + floor,  S' = S / (1 - g_K)."""
    K = a.codes.shape[1]
    nb = K // a.rc.block
    uo, g1, gK = _u_out(out_dtype), _gamma(nb + 1), _gamma(K)
    Sx = S / (1 - gK)
    return uo * (yq.abs() + (g1 + gK) * Sx) + g1 * Sx + FLOOR_OUT[out_dtype]


def kernel_bound(a: Operand, b: Operand, ref_q: torch.Tensor, S: torch.Tensor, out_dtype) -> torch.Tensor:
    """Per output bound of the emulated GEMM against ref_q, the computed float64 product of its decoded
    operands: the emulation bound plus ref_q's own rounding, g_K S'."""
    gK = _gamma(a.codes.shape[1])
    return emulation_bound(a, ref_q, S, out_dtype) + gK * S / (1 - gK)


def format_bound(a: Operand, b: Operand, out_dtype=torch.float32, lam: float = LAMBDA):
    """(tol, worst) per output of A B^T against the float64 product of the unquantized operands
    (the module docstring derives it). Both include the emulation's own rounding; the rounding of the
    caller's float64 reference is added by the caller (``_check_gemm``). worst is the rigorous bound
    (every element error at its largest, aligned); tol is the smaller of worst and the bound that
    replaces the stochastic operands' aligned sum by Hoeffding's term (nearest rounded operands keep
    their rigorous sum). With both operands rounded to nearest, tol is worst."""
    wa, da, ra, ea = _steps(a)
    wb, db, rb, eb = _steps(b)
    A, B = a.src, b.src
    Aa, Ba = A.abs(), B.abs()
    # Hoeffding only where the errors are independent: keyed stochastic rounding. Nearest rounding
    # is deterministic (a repeated quotient errs the same way every time), so its term is the
    # rigorous sum of each element's exact distance to the nearest format value times |b|.
    rand = torch.zeros((A.shape[0], B.shape[0]), dtype=F64, device=A.device)
    near = torch.zeros_like(rand)
    if a.stochastic:
        rand = rand + (wa * wa) @ (B * B).t()
    else:
        near = near + ea @ Ba.t()
    if b.stochastic:
        rand = rand + (A * A) @ (wb * wb).t()
    else:
        near = near + Aa @ eb.t()
    det = da @ Ba.t() + Aa @ db.t() + ra @ rb.t()
    bias = 0.0
    lin = ea @ Ba.t() + Aa @ eb.t()
    if a.stochastic or b.stochastic:
        bias = SR_BIAS * (wa @ Ba.t() + Aa @ wb.t())
    Aq, Bq = a.dequantize(), b.dequantize()
    Sq = Aq.abs() @ Bq.abs().t()
    yq = Aq @ Bq.t()
    kern = emulation_bound(a, yq, Sq, out_dtype)
    # every sum above is a float64 matmul of nonnegative terms over K, at most g_K below exact
    ev = 1.0 / (1 - _gamma(A.shape[1] + 1))
    worst = (lin + det + bias) * ev + kern
    tol = torch.minimum((lam / 2 * torch.sqrt(rand) + near + det + bias) * ev + kern, worst)
    return tol, worst


# ----------------------------------------------------------------------------- Hadamard rotation


def hadamard_signs(seed: int, n: int = 16, device=None) -> torch.Tensor:
    """n signs (+1 / -1, float64) from the keyed generator: sign i is the top bit of
    mix(stream_key(seed, "fp4train.hadamard") ^ i)."""
    k = rng.stream_key(rng.as_u64(int(seed)), "fp4train.hadamard")
    bits = [(rng.mix(k ^ i) >> 63) & 1 for i in range(n)]
    return torch.tensor([-1.0 if b else 1.0 for b in bits], dtype=F64, device=device)


def rotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """(H_n D) applied along the last dim of x [R, C] in chunks of n (C a multiple of n), H_n the
    Sylvester matrix of +1 / -1: a float64 butterfly (log2 n stages of sums and differences),
    rounded once to float32."""
    n = signs.numel()
    R, C = x.shape
    v = x.to(F64).reshape(R, C // n, n) * signs.to(x.device)
    h = 1
    while h < n:
        v = v.reshape(R, C // n, n // (2 * h), 2, h)
        a, b = v[:, :, :, 0, :], v[:, :, :, 1, :]
        v = torch.stack([a + b, a - b], dim=3)
        h *= 2
    return v.reshape(R, C).to(torch.float32)


def _rotation_bound(ra: torch.Tensor, rb: torch.Tensor, a0: torch.Tensor, b0: torch.Tensor, n: int) -> torch.Tensor:
    """|ra^T rb - (H D a0)^T (H D b0)| per output, ra and rb the float32 rotated operands [R, C]
    of a0 and b0 (rows the outputs, C the reduction). Each rotated value is the float64 butterfly
    (log2 n stages, each entry within g_(log2 n) sum_chunk |x| of exact) rounded once to float32
    (within u32 / (1 - u32) of the float64 value): with delta that per element error,
    |ra^T rb - exact| <= delta_a |rb| + |ra| delta_b + delta_a delta_b."""
    def delta(r, x0):
        R, C = x0.shape
        ga = _gamma(int(math.log2(n)))
        chunk = x0.to(F64).abs().view(R, C // n, n).sum(dim=2, keepdim=True).expand(R, C // n, n)
        chunk = chunk.reshape(R, C) / (1 - ga)
        return U32 / (1 - U32) * r.to(F64).abs() + ga * chunk / (1 - U32)
    da, db = delta(ra, a0), delta(rb, b0)
    A, B = ra.to(F64).abs(), rb.to(F64).abs()
    C = ra.shape[1]
    return (da @ B.t() + A @ db.t() + da @ db.t()) / (1 - _gamma(C + 1))


# ----------------------------------------------------------------------------- the linear


@dataclass
class _Seen:
    keys: Dict[Tuple, bool] = field(default_factory=dict)


_SEEN = _Seen()


def _sr_input(op: Operand):
    """(float32 values, scale exponents or None) exactly as ``quantize`` passed them to sround."""
    if op.exp is not None:
        return op.src.to(torch.float32), op.exp
    s = op.scales()
    q = torch.where(s > 0, op.src / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(s))
    return q.to(torch.float32), None


def _check_sr(op: Operand, gemm_name: str) -> None:
    """Gradient codes against the keyed definition: the first SR_SAMPLE elements in exact rationals
    (``sround.round_python``), and on CUDA every element against the CPU integer path."""
    key, site, step = op.key
    v, e = _sr_input(op)
    keep = (op.scales() > 0)
    got = torch.where(keep, op.codes, torch.zeros_like(op.codes)).reshape(-1).cpu()
    n = min(SR_SAMPLE, got.numel())
    ref = sround.round_python(v.reshape(-1)[:n].cpu(), op.rc.codec, key, site, step,
                              None if e is None else e.reshape(-1)[:n].cpu())
    ref = torch.where(keep.reshape(-1)[:n].cpu(), ref, torch.zeros_like(ref))
    dec = op.rc.codec.decode
    bad = int((dec(got[:n]) != dec(ref)).sum())
    if op.codes.is_cuda:
        full = sround.round_codes(v.cpu(), op.rc.codec, key, site, step,
                                  None if e is None else e.cpu(), backend="torch").reshape(-1)
        full = torch.where(keep.reshape(-1).cpu(), full, torch.zeros_like(full))
        bad += int((dec(got) != dec(full)).sum())
    if bad:
        raise FP4TrainCheckError(gemm_name, "quantizer", float(bad),
                                 f"{bad} stochastic rounding codes differ from the keyed definition")


def element_ratio(op: Operand) -> float:
    """Largest |decoded - source| / r over the elements of an operand, r the element's largest
    error under its rounding rule (``_steps``): at most 1 for a correct quantizer, rigorously, with
    no assumption on how the errors of different elements relate."""
    _, _, r, _ = _steps(op)
    err = (op.dequantize() - op.src).abs()
    # evaluation: err is one float64 subtraction (1 + u above exact); r is a sum of terms each one
    # subtraction and one multiply from exact (at most g_3 below): err <= r (1 + g_4)
    tol = r * (1 + _gamma(4))
    ratio = torch.where(err == 0, torch.zeros_like(err), err / torch.where(tol > 0, tol, torch.ones_like(tol)))
    ratio = torch.where((err > 0) & (tol == 0), torch.full_like(err, math.inf), ratio)
    return float(ratio.max())


def _check_gemm(name: str, a: Operand, b: Operand, y: torch.Tensor, ref_a: torch.Tensor,
                ref_b: torch.Tensor, div: float, stats: Dict, extra: Optional[torch.Tensor] = None) -> None:
    """Element bar of both operands, then the kernel bar and the format bar of one GEMM
    (y = A B^T / div; the reference is ref_a ref_b^T in float64, the unquantized operands, within
    g_K |ref_a| |ref_b|^T of exact)."""
    ref = ref_a @ ref_b.t()
    gR = _gamma(ref_a.shape[1])
    ref_err = gR * (ref_a.abs() @ ref_b.abs().t()) / (1 - gR)
    er = max(element_ratio(a), element_ratio(b))
    if not math.isfinite(er) or er > 1:
        raise FP4TrainCheckError(name, "element bar", er, "an operand element is further from its source "
                                 "than its rounding rule allows")
    Aq, Bq = a.dequantize(), b.dequantize()
    yq = (Aq @ Bq.t()) / div
    Sq = (Aq.abs() @ Bq.abs().t()) / div
    yd = y.to(F64)
    kt = kernel_bound(a, b, yq, Sq, y.dtype)
    kr = float(((yd - yq).abs() / kt).max())
    if not math.isfinite(kr) or kr > 1:
        raise FP4TrainCheckError(name, "kernel bar", kr, "the emulated GEMM differs from the float64 "
                                 "product of its own decoded operands")
    tol, worst = format_bound(a, b, y.dtype)
    tol, worst = tol / div + ref_err, worst / div + ref_err
    if extra is not None:
        tol, worst = tol + extra, worst + extra
    err = (yd - ref).abs()
    fr = float((err / tol).max())
    wr = float((err / worst).max())
    stats[name] = {"element_ratio": er, "kernel_ratio": kr, "format_ratio": fr, "worst_ratio": wr,
                   "rel_err": float(err.max() / ref.abs().max().clamp(min=1e-300))}
    if not math.isfinite(fr) or fr > 1:
        raise FP4TrainCheckError(name, "format bar", fr, "the result is further from the float64 product "
                                 "of the unquantized operands than the format's steps allow")


def _seen_key(mod, M, N, K, x2, w) -> Tuple:
    key = (M, N, K, x2.device.type, x2.dtype, w.dtype, mod.rc.name, mod.w2d, mod.hadamard)
    return key + ("mx_int8",) if getattr(mod, "mx_int8", False) else key


def _gemm(mod, name: str, a: Operand, b: Operand, out_dtype, check: bool) -> torch.Tensor:
    """``gemm``, or with ``mod.mx_int8`` the int8 row path (``quant/mxint8.py``), which must give
    the same bits: on a checked step its result is compared with ``gemm``'s bit for bit."""
    if not getattr(mod, "mx_int8", False):
        return gemm(a, b, out_dtype)
    from . import mxint8
    st: Dict = {}
    y = mxint8.gemm_int8_rows(a, b, out_dtype, stats=st)
    mod.int8_stats[name] = st
    if check:
        bad = mxint8.bits_differ(y, gemm(a, b, out_dtype))
        if bad:
            raise FP4TrainCheckError(name, "int8 row path", float(bad),
                                     f"{bad} outputs differ in bits from the float64 block path")
    return y


class _FP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, mod):
        rc = mod.rc
        G = rc.block
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        M, K = x2.shape
        N = w.shape[0]
        step = mod.step
        check = mod.verify and _seen_key(mod, M, N, K, x2, w) not in _SEEN.keys
        xq = quantize(x2, rc)
        wq = quantize(w.detach(), rc, tile=mod.w2d)
        y = _gemm(mod, "forward y = x W^T", xq, wq, x.dtype, check)
        if check:
            stats = {}
            _check_gemm("forward y = x W^T", xq, wq, y, x2.detach().to(F64), w.detach().to(F64), 1.0, stats)
            mod.last_check = stats
        ctx.save_for_backward(x2, w)
        ctx.wq, ctx.mod, ctx.step, ctx.check = wq, mod, step, check
        ctx.has_b = b is not None
        if b is not None:
            y = y + b.to(y.dtype)
        return y.reshape(*lead, N)

    @staticmethod
    def backward(ctx, gy):
        x2, w = ctx.saved_tensors
        mod, rc, step = ctx.mod, ctx.mod.rc, ctx.step
        G = rc.block
        M, K = x2.shape
        N = w.shape[0]
        g2 = gy.reshape(M, N)
        gdt = x2.dtype
        base = f"fp4train.{mod.layer_id}"
        gq = quantize(g2, rc, stochastic=True, key=mod.seed, site=base + ".dgrad", step=step)
        if mod.w2d:
            wt = ctx.wq.transpose_tiles()
        else:
            wt = quantize(w.detach().t().contiguous(), rc)
        dx = _gemm(mod, "input gradient dX = dY W", gq, wt, gdt, ctx.check)
        # weight gradient: reduce over tokens, padded with zero tokens to a whole block / chunk
        H = mod.hadamard
        step_m = max(G, H or 1)
        Mp = -(-M // step_m) * step_m
        gt = torch.zeros((N, Mp), dtype=torch.float32, device=g2.device)
        xt = torch.zeros((K, Mp), dtype=torch.float32, device=g2.device)
        gt[:, :M] = g2.t().to(torch.float32)
        xt[:, :M] = x2.t().to(torch.float32)
        div = 1.0
        gt0, xt0 = gt, xt
        if H:
            sg = hadamard_signs(mod.hadamard_seed, H, g2.device)
            gt, xt = rotate(gt, sg), rotate(xt, sg)
            div = float(H)
        gtq = quantize(gt, rc, stochastic=True, key=mod.seed, site=base + ".wgrad", step=step)
        xtq = quantize(xt, rc)
        dw = _gemm(mod, "weight gradient dW = dY^T X", gtq, xtq, torch.float64, ctx.check) / div  # exact: a power of two
        dw = dw.to(w.dtype)
        if ctx.check:
            stats = mod.last_check
            g64, x64, w64 = g2.detach().to(F64), x2.detach().to(F64), w.detach().to(F64)
            wd, wtd = ctx.wq.dequantize(), wt.dequantize()
            mism = int((wd.t() != wtd).sum())
            stats["transpose_mismatches"] = mism
            if mod.w2d and mism:
                raise FP4TrainCheckError("input gradient dX = dY W", "weight transpose", float(mism),
                                         f"{mism} weight values differ between the forward and the "
                                         "input gradient")
            _check_gemm("input gradient dX = dY W", gq, wt, dx, g64, w64.t(), 1.0, stats)
            extra = None
            if H:
                extra = _rotation_bound(gt, xt, gt0, xt0, H) / div
            _check_gemm("weight gradient dW = dY^T X", gtq, xtq, dw, g64.t(), x64.t(), div, stats,
                        extra=extra)
            _check_sr(gq, "input gradient dX = dY W")
            _check_sr(gtq, "weight gradient dW = dY^T X")
            _SEEN.keys[_seen_key(mod, M, N, K, x2, w)] = True
        db = g2.to(torch.float32).sum(0).to(w.dtype) if ctx.has_b else None
        return dx.reshape(*gy.shape[:-1], K), dw, db, None


class FP4TrainLinear(nn.Module):
    """nn.Linear whose training GEMMs run on FP4 (or emulated FP8) block scaled operands (module
    docstring). Any device; activations float32, bfloat16 or float16; the master weight stays in
    its own dtype. ``seed`` keys the stochastic rounding, ``layer_id`` separates the layers'
    draws, ``step`` (advanced by every training forward) separates the steps."""

    def __init__(self, lin: nn.Linear, fmt="nvfp4", seed: int = 0, layer_id: int = 0, w2d: bool = True,
                 hadamard: int = 16, hadamard_seed: Optional[int] = None, verify: bool = True,
                 mx_int8: bool = False):
        super().__init__()
        self.rc = recipe(fmt)
        if mx_int8 and self.rc.name != "mxfp4":
            raise FormatError(f"mx_int8 runs MXFP4 rows as int8 GEMMs; the {self.rc.name} recipe has no "
                              "power of two block scales (use fmt='mxfp4')")
        self.mx_int8 = bool(mx_int8)
        self.int8_stats: Dict = {}
        G = self.rc.block
        n, k = lin.weight.shape
        if k % G or n % G:
            raise FormatError(f"{self.rc.name}: a {n} x {k} weight is not a multiple of the {G} block")
        if hadamard not in (0, 2, 4, 8, 16, 32, 64):
            raise FormatError(f"hadamard must be 0 (off) or a power of two up to 64, got {hadamard}")
        self.weight = lin.weight
        self.bias = lin.bias
        self.seed, self.layer_id, self.w2d, self.hadamard = int(seed), int(layer_id), bool(w2d), int(hadamard)
        self.hadamard_seed = int(seed if hadamard_seed is None else hadamard_seed)
        self.verify = verify
        # the keyed rounding step, saved in state_dict so a resumed run draws what an
        # uninterrupted one would
        self.register_buffer("sr_step", torch.zeros((), dtype=torch.int64, device=lin.weight.device))
        self.last_check: Dict = {}

    @property
    def step(self) -> int:
        """Training steps taken (the stochastic rounding step of the next one)."""
        return int(self.sr_step)

    @step.setter
    def step(self, v: int) -> None:
        """Set the stochastic rounding step (for a resumed run).

        Args:
            v: the step.
        """
        self.sr_step.fill_(int(v))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The FP4 linear of ``x``, checked against float64 on the first step of each shape."""
        if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise FormatError(f"FP4 training takes float32, bfloat16 or float16 activations, got {x.dtype}")
        y = _FP4LinearFn.apply(x, self.weight, self.bias, self)
        if torch.is_grad_enabled() and self.training:
            with torch.no_grad():
                self.sr_step += 1
        return y


def convert(model: nn.Module, fmt="nvfp4", keep=("lm_head",), seed: int = 0, **kw) -> nn.Module:
    """Replace every nn.Linear of ``model`` (in place) by FP4TrainLinear sharing its parameters,
    except the names in ``keep`` (and their children) and layers whose shape is not a multiple of
    the block, which stay as they are (the recipe keeps some layers in higher precision)."""
    rc = recipe(fmt)
    i = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or any(name == s or name.startswith(s + ".") for s in keep):
            continue
        n, k = mod.weight.shape
        if n % rc.block or k % rc.block:
            continue
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, leaf,
                FP4TrainLinear(mod, rc, seed=seed, layer_id=i, **kw))
        i += 1
    return model
