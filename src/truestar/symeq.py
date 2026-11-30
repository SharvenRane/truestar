"""Exact arithmetic equivalence of a candidate kernel against its reference (TS1570 to TS1572).

A tolerance cannot see a fault smaller than the rounding a correct kernel is allowed: a float16
GEMM scaled by 1.001 or one bfloat16 tile scaled by 1 + 2^-7 passes any bound that also passes
the correct kernel. This module asks a different question: do the two kernels compute the same
function of their inputs in exact real arithmetic, with every rounding taken as the identity?
Rounding is a separate concern, already bounded by `truestar.tolerance`.

How. Both kernels run on the example inputs under a dispatch mode that shadows every floating
tensor with its value at a random point of a finite field: each input element gets a random
residue modulo the safe prime P = 2Q + 1 and, independently, modulo Q. Ring operations act on both
residues; division uses the field inverse; exp maps the residue modulo Q to G^r modulo P, where G
has order Q, so exp(a + b) = exp(a) exp(b) holds exactly and a softmax computed with any running
max (online softmax, flash attention) gives the same value as the plain one. sqrt, erf and log are
uninterpreted: a keyed hash of their argument, the same function on both sides. Movement ops
(views, slices, indexing, padding, concatenation, in place writes) move residues as they move
values; masks and indices come from the concrete run.

Two rational functions that differ as functions differ at a random field point with probability
at least 1 - d/P (Schwartz and Zippel; P is about 2^31, d the degree). So:

* NOT EQUIVALENT: some output element has different residues. That is a proof the two compute
  different real functions (modulo the uninterpreted functions, which both sides must use the same
  way; when they do not, the verdict is UNKNOWN). The witness is the element, the seed and the
  two residues, plus both concrete outputs there.
* EQUIVALENT: every output element agrees: equal as real functions with probability at least
  1 - d/P per element (two trials when asked).
* UNKNOWN, with a reason: the outputs differ only where a selection (max, min, clamp, abs)
  decides, the two use different uninterpreted functions, an op is not modeled, values are
  written by a custom kernel launch (Triton, CUDA extensions: no ATen op computes them), a value
  is read back into Python, the kernel draws random numbers, or the work is too large.

A selection (max and friends) is uninterpreted too: a keyed hash of its operands, symmetric for max
and min, so the same call on the same values gives the same value and relu equals clamp_min(0).
Online softmax only uses its maxes in ways that cancel. Where the outputs differ, a second run with
another key shows which differing elements depend on a selection; those are left out.

Constants. A Python float or a constant tensor is its exact binary value, except that a value
within a few float64 ulps of a simple rational (denominator up to 4096) or of the square root of
one is taken as that number: x / 6 and x * (1 / 6) agree, a float32 rounded 1/6 does not.
"""

from __future__ import annotations

import math
import time
import zlib
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

P = 2147483579          # safe prime, P = 2Q + 1, (P - 1)^2 < 2^63
Q = 1073741789
G = 9                    # a square, so of order Q in the multiplicative group modulo P
MODS = (P, Q)

EQUIVALENT, NOT_EQUIVALENT, UNKNOWN = "equivalent", "not_equivalent", "unknown"

# Flags per element: what the value is when it is not an ordinary number.
FIN, POS, NEG, NAN, UNDEF, OPAQUE = 0, 1, -1, 2, 3, 4

MAX_ELEMENTS = 60_000_000      # residues held at once (17 bytes each: about 1 GB)
MAX_MACS = 40_000_000_000      # multiply adds in matmuls and convolutions, both moduli


class _Abort(Exception):
    pass


class _ZeroInverse(Exception):
    pass


# ----------------------------------------------------------------------------- field arithmetic


def _powmod_vec(base: torch.Tensor, e: int, m: int) -> torch.Tensor:
    out = torch.ones_like(base)
    b = base % m
    while e:
        if e & 1:
            out = out * b % m
        b = b * b % m
        e >>= 1
    return out


def _inv(x: torch.Tensor, m: int) -> torch.Tensor:
    x = x % m
    if bool((x == 0).any()):
        raise _ZeroInverse()
    return _powmod_vec(x, m - 2, m)


_GPOW = [pow(G, 1 << i, P) for i in range(31)]


def _exp_q_to_p(rq: torch.Tensor) -> torch.Tensor:
    out = torch.ones_like(rq)
    r = rq.clone()
    for i in range(31):
        bit = (r >> i) & 1
        if bool(bit.any()):
            out = torch.where(bit.bool(), out * _GPOW[i] % P, out)
    return out


def _splitmix(x: np.ndarray, key: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64) + np.uint64((key * 0x9E3779B97F4A7C15) % (1 << 64))
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def _bilinear(op: Callable, a: torch.Tensor, b: torch.Tensor, m: int, k: int) -> torch.Tensor:
    """op(a, b) mod m for an op bilinear in a and b (matmul, convolution), exactly: the residues
    are split in 16 bit halves and each part runs in float64, whose sums of k products below 2^32
    are exact while k < 2^21."""
    if k >= (1 << 21):
        raise _Abort(f"contraction of {k} terms is too long for exact float64 parts")
    ah, al = (a >> 16).double(), (a & 0xFFFF).double()
    bh, bl = (b >> 16).double(), (b & 0xFFFF).double()
    hh = op(ah, bh).to(torch.int64) % m
    mid = (op(ah, bl).to(torch.int64) + op(al, bh).to(torch.int64)) % m
    ll = op(al, bl).to(torch.int64) % m
    return ((hh * (1 << 16) % m) * (1 << 16) % m + mid * (1 << 16) % m + ll) % m


# ----------------------------------------------------------------------------- constants


def _ulp(x: float) -> float:
    return math.ulp(x) if x != 0 else 5e-324


def _squarefree(n: int) -> Tuple[int, int]:
    """n = k^2 s with s squarefree: (k, s). n below 2^24."""
    k, s, f = 1, n, 2
    while f * f <= s:
        while s % (f * f) == 0:
            s //= f * f
            k *= f
        f += 1
    return k, s


def _frac_res(fr: Fraction, m: int) -> int:
    den = fr.denominator % m
    if den == 0:
        raise _ZeroInverse()
    return fr.numerator % m * pow(den, m - 2, m) % m


class _Oracle:
    """Uninterpreted functions: a keyed hash of the argument's two residues."""

    def __init__(self, key: int):
        self.key = key

    def __call__(self, name: str, rp: torch.Tensor, rq: torch.Tensor):
        k = (zlib.crc32(name.encode()) << 20) ^ self.key
        x = (rp.cpu().numpy().astype(np.uint64) << np.uint64(31)) ^ rq.cpu().numpy().astype(
            np.uint64)
        hp = _splitmix(x, k) % np.uint64(P)
        hq = _splitmix(x, k ^ 0x5DEECE66D) % np.uint64(Q)
        return (torch.from_numpy(hp.astype(np.int64)).reshape(rp.shape),
                torch.from_numpy(hq.astype(np.int64)).reshape(rp.shape))


def _const_scalar(c: float, oracle: _Oracle) -> Tuple[int, int, int]:
    """(residue mod P, residue mod Q, flag) of a constant, snapped to a simple closed form when
    it is within a few float64 ulps of one."""
    if math.isnan(c):
        return 0, 0, NAN
    if math.isinf(c):
        return 0, 0, (POS if c > 0 else NEG)
    if c == int(c) and abs(c) < 2 ** 62:
        n = int(c)
        return n % P, n % Q, FIN
    fr = Fraction(c).limit_denominator(4096)
    if abs(float(fr) - c) <= 4 * _ulp(c):
        return _frac_res(fr, P), _frac_res(fr, Q), FIN
    sq = Fraction(c * c).limit_denominator(4096)
    if 0 < sq.numerator < (1 << 24) and abs(float(sq) - c * c) <= 8 * _ulp(c * c):
        a, b = sq.numerator, sq.denominator
        k, s = _squarefree(a * b)
        sign = 1 if c > 0 else -1
        sp, sq_ = oracle("sqrt", torch.tensor([s % P]), torch.tensor([s % Q]))
        coef = Fraction(sign * k, b)
        return (_frac_res(coef, P) * int(sp[0]) % P, _frac_res(coef, Q) * int(sq_[0]) % Q, FIN)
    fr = Fraction(c)
    return _frac_res(fr, P), _frac_res(fr, Q), FIN


def _const_tensor(t: torch.Tensor, oracle: _Oracle):
    """Residues and flags of a constant tensor (its concrete values)."""
    from .kernel.verify import to_host_f64      # MPS: to the CPU first, then widened (docs/METAL.md)
    x = to_host_f64(t).reshape(-1)
    n = x.numel()
    uniq = torch.unique(x) if n else x
    if uniq.numel() <= 256:
        table = {float(u): _const_scalar(float(u), oracle) for u in uniq.tolist()}
        vals = x.tolist()
        rp = torch.tensor([table[v][0] if v == v else 0 for v in vals], dtype=torch.int64)
        rq = torch.tensor([table[v][1] if v == v else 0 for v in vals], dtype=torch.int64)
        fl = torch.tensor([table[v][2] if v == v else NAN for v in vals], dtype=torch.int8)
        return rp, rq, fl
    fl = torch.zeros(n, dtype=torch.int8)
    fl[torch.isnan(x)] = NAN
    fl[torch.isposinf(x)] = POS
    fl[torch.isneginf(x)] = NEG
    xf = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    mant, ex = torch.frexp(xf)
    num = (mant * 2.0 ** 53).to(torch.int64)
    e = ex.to(torch.int64) - 53
    out = []
    for m in MODS:
        base = num % m
        lo, hi = int(e.min()) if n else 0, int(e.max()) if n else 0
        table = torch.tensor([pow(2, k, m) if k >= 0 else pow(pow(2, -k, m), m - 2, m)
                              for k in range(lo, hi + 1)], dtype=torch.int64)
        out.append(base * table[e - lo] % m)
    return out[0], out[1], fl


# ----------------------------------------------------------------------------- shadows


@dataclass
class _Shadow:
    rp: torch.Tensor   # flat over the storage, int64
    rq: torch.Tensor
    fl: torch.Tensor   # int8
    dtype: torch.dtype
    sym: bool = True
    kinds: frozenset = frozenset()
    tags: frozenset = frozenset()


@dataclass
class _Val:
    """Residues of one tensor's logical elements."""
    rp: torch.Tensor
    rq: torch.Tensor
    fl: torch.Tensor
    sym: bool
    kinds: frozenset
    tags: frozenset

    @property
    def shape(self):
        return self.rp.shape


def _key(t: torch.Tensor):
    return (str(t.device), t.untyped_storage().data_ptr())


def _merge(vals) -> Tuple[bool, frozenset, frozenset]:
    vals = [v for v in vals if isinstance(v, _Val)]
    return (any(v.sym for v in vals), frozenset().union(*[v.kinds for v in vals]),
            frozenset().union(*[v.tags for v in vals]))


_VIEW_OPS = {
    "view", "_unsafe_view", "alias", "detach", "expand", "permute", "transpose", "t", "slice",
    "select", "unsqueeze", "squeeze", "as_strided", "diagonal", "unfold", "split", "split_with_sizes",
    "chunk", "unbind", "narrow", "lift_fresh", "_reshape_alias", "reshape", "flatten",
    "view_as", "expand_as", "movedim", "swapaxes", "squeeze_", "unsqueeze_", "t_", "transpose_",
    "tensor_split", "_neg_view", "_conj", "resolve_conj", "resolve_neg", "numpy_T", "mT",
}
# Ops that only move elements: applied to the residues and flags as they are.
_MOVE_OPS = {
    "clone", "contiguous", "index", "index_select", "gather", "flip", "roll", "repeat", "tril",
    "triu", "slice_scatter", "select_scatter", "diagonal_scatter", "as_strided_scatter",
    "index_put", "index_put_", "_index_put_impl_", "take", "expand_copy", "permute_copy",
    "view_copy", "_unsafe_view_copy", "unfold_copy", "narrow_copy", "slice_copy", "select_copy",
    "transpose_copy", "t_copy", "squeeze_copy", "unsqueeze_copy", "alias_copy", "repeat_interleave",
    "masked_select", "nonzero_static", "lift_fresh_copy", "_unsafe_index", "unbind_copy",
    "split_copy", "split_with_sizes_copy", "diag_embed", "diagonal_copy", "tile", "stack",
    "cat", "hstack", "vstack", "pixel_shuffle", "pixel_unshuffle", "channel_shuffle",
}
# Selections: a fresh value (left out unless it cancels).
_SELECT_OPS = {
    "amax", "amin", "maximum", "minimum", "max", "min", "clamp", "clamp_min", "clamp_max",
    "relu", "abs", "sign", "hardtanh", "relu6", "leaky_relu", "elu", "hardsigmoid", "hardswish",
    "threshold", "floor", "ceil", "round", "trunc", "frac", "fmax", "fmin", "cummax", "cummin",
    "sort", "topk", "kthvalue", "median", "nanmedian", "mode", "max_pool2d", "max_pool1d",
    "max_pool3d", "max_pool2d_with_indices", "max_pool3d_with_indices", "_prelu_kernel", "sgn",
    "clip", "logcumsumexp", "fmod", "remainder", "floor_divide", "signbit", "nan_to_num",
}
_RANDOM_OPS = {"rand", "randn", "randint", "rand_like", "randn_like", "randint_like", "normal",
               "uniform", "uniform_", "normal_", "bernoulli", "bernoulli_", "multinomial",
               "randperm", "native_dropout", "exponential_", "geometric_", "random_",
               "cauchy_", "log_normal_"}
_CREATE_OPS = {"empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided",
               "zeros", "zeros_like", "new_zeros", "ones", "ones_like", "new_ones", "full",
               "full_like", "new_full", "scalar_tensor", "fill", "fill_", "zero_", "arange",
               "linspace", "eye", "tensor"}


class _Run:
    """One shadowed execution."""

    def __init__(self, seed: int, sel_seed: int, oracle: _Oracle, deadline: float = math.inf):
        self.deadline = deadline
        self.shadows: Dict[Any, _Shadow] = {}
        self.keep: List[torch.Tensor] = []
        self.tainted = set()     # storages of integer tensors computed from symbolic floats
        self.seed = seed
        self.sel_oracle = _Oracle(0x5E1EC7 + 104729 * sel_seed)
        self.oracle = oracle
        self.unmodeled: Dict[str, int] = {}
        self.elements = 0
        self.macs = 0
        self.leaks: Dict[str, int] = {}
        self.random = False

    # ------------------------------------------------------------------ storage level
    def _flat(self, t: torch.Tensor) -> torch.Tensor:
        s = t.untyped_storage()
        n = s.nbytes() // t.element_size()
        return torch.empty(0, dtype=t.dtype, device=t.device).set_(s, 0, (n,), (1,))

    def _grow(self, n: int):
        self.elements += n
        if self.elements > _CUR["max_elements"]:
            raise _Abort(f"more than {_CUR['max_elements']} shadow elements")

    def register_leaf(self, t: torch.Tensor, key: str):
        """Random residues for every element of t's storage, seeded by the seed and key."""
        flat = self._flat(t)
        n = flat.numel()
        self._grow(n)
        g = torch.Generator().manual_seed((self.seed * 1000003 + zlib.crc32(key.encode()))
                                          % (2 ** 62))
        rp = torch.randint(0, P, (n,), generator=g, dtype=torch.int64)
        rq = torch.randint(0, Q, (n,), generator=g, dtype=torch.int64)
        self.shadows[_key(t)] = _Shadow(rp, rq, torch.zeros(n, dtype=torch.int8), t.dtype, True)
        self.keep.append(t)

    def _materialize(self, t: torch.Tensor) -> _Shadow:
        k = _key(t)
        sh = self.shadows.get(k)
        if sh is not None:
            return sh
        flat = self._flat(t)
        self._grow(flat.numel())
        if k in self.tainted:
            n = flat.numel()
            sh = _Shadow(torch.zeros(n, dtype=torch.int64), torch.zeros(n, dtype=torch.int64),
                         torch.full((n,), OPAQUE, dtype=torch.int8), t.dtype, True,
                         tags=frozenset({"bits"}))
        else:
            rp, rq, fl = _const_tensor(flat, self.oracle)
            sh = _Shadow(rp, rq, fl, t.dtype, False)
        self.shadows[k] = sh
        self.keep.append(t)
        return sh

    def read(self, t: torch.Tensor) -> _Val:
        sh = self._materialize(t)
        size, stride, off = tuple(t.shape), tuple(t.stride()), t.storage_offset()

        def view(a):
            return torch.as_strided(a, size, stride, off).clone()
        if sh.dtype.is_floating_point != t.dtype.is_floating_point or \
                torch.empty(0, dtype=sh.dtype).element_size() != t.element_size():
            z = torch.zeros(size, dtype=torch.int64)
            return _Val(z, z.clone(), torch.full(size, OPAQUE, dtype=torch.int8), True,
                        sh.kinds, sh.tags | {"bits"})
        return _Val(view(sh.rp), view(sh.rq), view(sh.fl), sh.sym, sh.kinds, sh.tags)

    def write(self, t: torch.Tensor, v: _Val, fresh: bool):
        """Store v as the values of t (a fresh tensor, or an in place write into a view)."""
        if t.numel() == 0:
            return
        size, stride, off = tuple(t.shape), tuple(t.stride()), t.storage_offset()
        k = _key(t)
        if fresh:
            n = self._flat(t).numel()
            self._grow(n)
            self.shadows[k] = _Shadow(torch.zeros(n, dtype=torch.int64),
                                      torch.zeros(n, dtype=torch.int64),
                                      torch.full((n,), UNDEF, dtype=torch.int8), t.dtype, v.sym,
                                      v.kinds, v.tags)
            self.keep.append(t)
        sh = self._materialize(t)
        if not fresh:
            sh.sym = sh.sym or v.sym
            sh.kinds = sh.kinds | v.kinds
            sh.tags = sh.tags | v.tags
        for dst, src in ((sh.rp, v.rp), (sh.rq, v.rq), (sh.fl, v.fl)):
            torch.as_strided(dst, size, stride, off).copy_(src.broadcast_to(size))

    # ------------------------------------------------------------------ helpers
    def const(self, c, like_shape=()) -> _Val:
        if isinstance(c, bool):
            c = float(c)
        rp, rq, fl = _const_scalar(float(c), self.oracle)
        return _Val(torch.full(like_shape, rp, dtype=torch.int64),
                    torch.full(like_shape, rq, dtype=torch.int64),
                    torch.full(like_shape, fl, dtype=torch.int8), False, frozenset(), frozenset())

    def opaque(self, shape, why: str, base: Sequence[_Val] = ()) -> _Val:
        self.unmodeled[why] = self.unmodeled.get(why, 0) + 1
        sym, kinds, tags = _merge(base)
        z = torch.zeros(shape, dtype=torch.int64)
        return _Val(z, z.clone(), torch.full(shape, OPAQUE, dtype=torch.int8), True, kinds,
                    tags | {"unmodeled"})


# ----------------------------------------------------------------------------- value algebra


def _poison(*fls):
    out = None
    for f in fls:
        bad = torch.where(f >= NAN, f, torch.zeros_like(f))
        out = bad if out is None else torch.maximum(out, bad)
    return out


def _add(a: _Val, b: _Val, sub=False) -> _Val:
    fb = -b.fl if sub else b.fl
    fb = torch.where(b.fl >= NAN, b.fl, fb)
    fa = a.fl
    fa, fb = torch.broadcast_tensors(fa, fb)
    out = torch.where(fb == FIN, fa, torch.where(fa == FIN, fb, torch.where(
        fa == fb, fa, torch.full_like(fa, NAN))))
    out = torch.where((fa >= NAN) | (fb >= NAN), torch.maximum(fa, fb).clamp_min(NAN), out)
    rp = (a.rp - b.rp) % P if sub else (a.rp + b.rp) % P
    rq = (a.rq - b.rq) % Q if sub else (a.rq + b.rq) % Q
    return _Val(rp, rq, out.to(torch.int8), *_merge([a, b]))


def _mul(a: _Val, b: _Val) -> _Val:
    fa, fb = torch.broadcast_tensors(a.fl, b.fl)
    both_inf = (fa.abs() == 1) & (fb.abs() == 1)
    out = torch.where((fa == FIN) & (fb == FIN), torch.zeros_like(fa),
                      torch.where(both_inf, fa * fb, torch.full_like(fa, OPAQUE)))
    out = torch.where((fa >= NAN) | (fb >= NAN), torch.maximum(fa, fb).clamp_min(NAN), out)
    return _Val(a.rp * b.rp % P, a.rq * b.rq % Q, out.to(torch.int8), *_merge([a, b]))


def _recip(a: _Val) -> _Val:
    fl = torch.where(a.fl == FIN, a.fl, torch.where(a.fl.abs() == 1, torch.zeros_like(a.fl),
                                                     a.fl))
    rp = torch.where(a.fl == FIN, a.rp, torch.ones_like(a.rp))
    rq = torch.where(a.fl == FIN, a.rq, torch.ones_like(a.rq))
    ip = _inv(rp, P)
    iq = _inv(rq, Q) if "noq" not in a.tags else torch.zeros_like(rq)
    ip = torch.where(a.fl.abs() == 1, torch.zeros_like(ip), ip)
    iq = torch.where(a.fl.abs() == 1, torch.zeros_like(iq), iq)
    return _Val(ip, iq, fl, a.sym, a.kinds, a.tags)


def _neg(a: _Val) -> _Val:
    fl = torch.where(a.fl.abs() == 1, -a.fl, a.fl)
    return _Val((-a.rp) % P, (-a.rq) % Q, fl, a.sym, a.kinds, a.tags)


def _exp(run: _Run, a: _Val) -> _Val:
    """exp(a) = G^(a mod Q) mod P. Its residue mod Q has no meaning: the result is tagged "noq"
    and its Q residues are left out of every comparison. The exp of a "noq" value (exp of an
    exp) is uninterpreted."""
    if "noq" in a.tags:
        return _uf(run, "exp", a)
    rp = _exp_q_to_p(a.rq)
    fl = a.fl.clone()
    rp = torch.where(a.fl == NEG, torch.zeros_like(rp), rp)
    fl = torch.where(a.fl == NEG, torch.zeros_like(fl), fl)
    return _Val(rp, torch.zeros_like(rp), fl, a.sym, a.kinds, a.tags | {"noq"})


def _uf(run: _Run, name: str, a: _Val) -> _Val:
    hp, hq = run.oracle(name, a.rp, a.rq if "noq" not in a.tags else torch.zeros_like(a.rq))
    fl = torch.where(a.fl == FIN, a.fl, torch.full_like(a.fl, OPAQUE))
    return _Val(hp, hq, fl, a.sym, a.kinds | {name}, a.tags)


def _sum(a: _Val, dims, keepdim) -> _Val:
    if dims is None or (isinstance(dims, (list, tuple)) and len(dims) == 0):
        dims = list(range(a.rp.dim()))
    dims = [dims] if isinstance(dims, int) else list(dims)
    if a.rp.dim() == 0:
        return a
    n = 1
    for d in dims:
        n *= a.rp.shape[d]
    if n >= (1 << 31):
        raise _Abort("reduction too long")
    rp = a.rp.sum(dims, keepdim=keepdim) % P
    rq = a.rq.sum(dims, keepdim=keepdim) % Q
    pos = (a.fl == POS).any(dims, keepdim=keepdim) if dims else a.fl == POS
    neg = (a.fl == NEG).any(dims, keepdim=keepdim)
    bad = torch.where(a.fl >= NAN, a.fl, torch.zeros_like(a.fl)).amax(dims, keepdim=keepdim)
    fl = torch.where(pos & neg, torch.full_like(bad, NAN),
                     torch.where(pos, torch.full_like(bad, POS),
                                 torch.where(neg, torch.full_like(bad, NEG),
                                             torch.zeros_like(bad))))
    fl = torch.where(bad >= NAN, torch.maximum(bad, fl.clamp_min(0)), fl)
    return _Val(rp, rq, fl.to(torch.int8), a.sym, a.kinds, a.tags)


_CUR = {"oracle": None, "max_elements": MAX_ELEMENTS, "max_macs": MAX_MACS}


def _scale(a: _Val, c) -> _Val:
    if isinstance(c, Fraction):
        rp, rq, fl = _frac_res(c, P), _frac_res(c, Q), FIN
    else:
        rp, rq, fl = _const_scalar(float(c), _CUR["oracle"])
    return _mul(a, _Val(torch.tensor(rp), torch.tensor(rq), torch.tensor(fl, dtype=torch.int8),
                        False, frozenset(), frozenset()))


def _sqrt(run, a):
    return _uf(run, "sqrt", a)


def _mean(a: _Val, dims, keepdim) -> _Val:
    if dims is None or (isinstance(dims, (list, tuple)) and len(dims) == 0):
        dims = list(range(a.rp.dim()))
    dims = [dims] if isinstance(dims, int) else list(dims)
    n = 1
    for d in dims:
        n *= a.rp.shape[d]
    return _scale(_sum(a, dims, keepdim), Fraction(1, n) if n else 0)


def _matmul(run: _Run, a: _Val, b: _Val, op=torch.matmul, k=None) -> _Val:
    k = a.rp.shape[-1] if k is None else k
    out_p = _bilinear(op, a.rp, b.rp, P, k)
    run.macs += 8 * out_p.numel() * k
    if run.macs > _CUR["max_macs"]:
        raise _Abort(f"more than {_CUR['max_macs']:.0e} multiply adds")
    out_q = _bilinear(op, a.rq, b.rq, Q, k)
    bad = bool((a.fl != FIN).any()) or bool((b.fl != FIN).any())
    fl = torch.full(out_p.shape, OPAQUE if bad else FIN, dtype=torch.int8)
    return _Val(out_p, out_q, fl, *_merge([a, b]))


def _softmax(run: _Run, x: _Val, dim: int) -> _Val:
    e = _exp(run, x)
    s = _sum(e, [dim], True)
    return _mul(e, _recip(s))


# ----------------------------------------------------------------------------- the op table


def _arg(args, kwargs, i, name, default=None):
    if name in kwargs:
        return kwargs[name]
    return args[i] if len(args) > i else default


class _Mode(TorchDispatchMode):
    def __init__(self, run: _Run):
        super().__init__()
        self.run = run

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if time.perf_counter() > self.run.deadline:
            raise _Abort("time budget spent")
        run = self.run
        flat_in, _ = tree_flatten((args, kwargs))
        in_tensors = [t for t in flat_in if isinstance(t, torch.Tensor)]
        name = func.overloadpacket.__name__ if hasattr(func, "overloadpacket") else str(func)
        ns = getattr(func, "namespace", "aten")
        mutated = []
        schema = getattr(func, "_schema", None)
        if schema is not None:
            for i, a in enumerate(schema.arguments):
                if a.alias_info is not None and a.alias_info.is_write:
                    v = kwargs.get(a.name, args[i] if i < len(args) and not a.kwarg_only
                                   else None)
                    if isinstance(v, torch.Tensor):
                        mutated.append(v)
        # Residues of float inputs, read before the op runs (in place ops overwrite them).
        pre: Dict[int, _Val] = {}
        for t in in_tensors:
            if t.is_floating_point() and t.numel() and id(t) not in pre:
                pre[id(t)] = run.read(t)
        in_storages = {_key(t) for t in in_tensors}
        tainted_in = any(_key(t) in run.tainted for t in in_tensors if not t.is_floating_point())
        sym_in = any(v.sym for v in pre.values()) or tainted_in
        out = func(*args, **kwargs)
        outs = [t for t in tree_flatten(out)[0] if isinstance(t, torch.Tensor)]
        if sym_in and not outs and out is not None:  # a number read back into Python
            run.leaks[name] = run.leaks.get(name, 0) + 1
        if name in _RANDOM_OPS:
            run.random = True
            for t in outs + mutated:
                if t.is_floating_point():
                    run.shadows.pop(_key(t), None)
                    sh = run._materialize(t)
                    sh.tags = sh.tags | {"random"}
            return out
        if name in _VIEW_OPS and not mutated:
            src = in_tensors[0] if in_tensors else None
            for o in outs:
                if src is None:
                    break
                if _key(o) in in_storages:
                    if o.is_floating_point() != src.is_floating_point() and \
                            (sym_in or _key(src) in run.shadows):
                        run.tainted.add(_key(o))  # bits of a float read as integers
                    continue
                v = pre.get(id(src))  # a view op that copied
                if o.is_floating_point() and v is not None:
                    run.write(o, _Val(v.rp.reshape(o.shape), v.rq.reshape(o.shape),
                                      v.fl.reshape(o.shape), v.sym, v.kinds, v.tags), fresh=True)
                elif not o.is_floating_point() and sym_in:
                    run.tainted.add(_key(o))
            return out
        try:
            res = self._compute(func, name, ns, args, kwargs, pre, outs, sym_in, mutated)
        except (_Abort, _ZeroInverse):
            raise
        except Exception as exc:  # a handler that does not fit this call: unmodeled
            res = {i: run.opaque(tuple(o.shape), f"{name} ({type(exc).__name__}: {exc})"[:120],
                                 list(pre.values()))
                   for i, o in enumerate(outs) if o.is_floating_point()} if sym_in else None
        for i, o in enumerate(outs):
            if not o.is_floating_point():
                if sym_in:
                    run.tainted.add(_key(o))
                continue
            v = res.get(i) if isinstance(res, dict) else None
            fresh = _key(o) not in in_storages
            if v is None:
                if not sym_in:  # a constant: read from its concrete values when used
                    if not fresh:
                        run.shadows.pop(_key(o), None)
                    continue
                v = run.opaque(tuple(o.shape), name if ns == "aten" else f"{ns}::{name}",
                               list(pre.values()))
            run.write(o, v, fresh=fresh)
        # Arguments written in place that are not returned (running statistics): not modeled.
        written = {_key(o) for o in outs}
        for m in mutated:
            if _key(m) not in written and m.is_floating_point():
                if sym_in:
                    run.write(m, run.opaque(tuple(m.shape), f"{name} writes an argument",
                                            list(pre.values())), fresh=False)
                else:
                    run.shadows.pop(_key(m), None)
        return out

    # ------------------------------------------------------------------
    def _compute(self, func, name, ns, args, kwargs, pre, outs, sym_in, mutated):
        run = self.run
        if ns != "aten":
            return None

        def V(x, shape=None):
            if isinstance(x, torch.Tensor):
                if not x.is_floating_point():
                    if _key(x) in run.tainted:
                        return run.opaque(tuple(x.shape), "integer values from floats")
                    rp, rq, fl = _const_tensor(x, run.oracle)
                    s = tuple(x.shape)
                    return _Val(rp.reshape(s), rq.reshape(s), fl.reshape(s), False, frozenset(),
                                frozenset())
                return pre[id(x)] if id(x) in pre else run.read(x)
            return run.const(x)

        o0 = outs[0] if outs else None
        oshape = tuple(o0.shape) if o0 is not None else ()
        base = name[:-1] if name.endswith("_") and name not in ("index_put_",
                                                                  "_index_put_impl_") else name

        # creation
        if base in ("empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided"):
            z = torch.zeros(oshape, dtype=torch.int64)
            return {0: _Val(z, z.clone(), torch.full(oshape, UNDEF, dtype=torch.int8), False,
                            frozenset(), frozenset())}
        if base in ("zeros", "zeros_like", "new_zeros", "zero"):
            return {0: run.const(0.0, oshape)}
        if base in ("ones", "ones_like", "new_ones"):
            return {0: run.const(1.0, oshape)}
        if base in ("full", "new_full"):
            return {0: run.const(_arg(args, kwargs, 1, "fill_value"), oshape)}
        if base == "full_like":
            return {0: run.const(_arg(args, kwargs, 1, "fill_value"), oshape)}
        if base == "fill":
            v = V(args[1])
            return {0: _Val(v.rp.broadcast_to(oshape), v.rq.broadcast_to(oshape),
                            v.fl.broadcast_to(oshape), v.sym, v.kinds, v.tags)}
        if base == "scalar_tensor":
            return {0: run.const(args[0], oshape)}
        if base in ("arange", "linspace", "eye", "lift_fresh_copy", "tensor"):
            return None

        # copies and conversions: rounding is the identity
        if base in ("_to_copy", "to", "_to_dtype", "type_as", "clone", "contiguous", "copy",
                    "_copy_from", "_copy_from_and_resize", "detach_copy"):
            if base in ("copy", "_copy_from", "_copy_from_and_resize"):
                src = args[1] if base == "copy" else args[0]
            else:
                src = args[0]
            if not src.is_floating_point():
                return {0: V(src)}
            v = V(src)
            return {0: _Val(*(x.broadcast_to(oshape).clone() for x in (v.rp, v.rq, v.fl)),
                            v.sym, v.kinds, v.tags)}

        # arithmetic
        if base in ("add", "sub", "rsub"):
            a, b = V(args[0]), V(args[1])
            alpha = _arg(args, kwargs, 2, "alpha", 1)
            if alpha != 1:
                b = _mul(b, run.const(alpha))
            if base == "rsub":
                return {0: _add(b, a, sub=True)}
            return {0: _add(a, b, sub=(base == "sub"))}
        if base == "mul":
            return {0: _mul(V(args[0]), V(args[1]))}
        if base == "div":
            mode = kwargs.get("rounding_mode")
            if mode is not None:
                return {0: run.opaque(oshape, f"div with rounding_mode={mode}",
                                      [V(args[0]), V(args[1])])}
            return {0: _mul(V(args[0]), _recip(V(args[1])))}
        if base == "reciprocal":
            return {0: _recip(V(args[0]))}
        if base == "neg":
            return {0: _neg(V(args[0]))}
        if base == "square":
            a = V(args[0])
            return {0: _mul(a, a)}
        if base in ("addcmul", "addcdiv"):
            s, t1, t2 = V(args[0]), V(args[1]), V(args[2])
            val = _arg(args, kwargs, 3, "value", 1)
            prod = _mul(t1, t2) if base == "addcmul" else _mul(t1, _recip(t2))
            return {0: _add(s, _mul(prod, run.const(val)))}
        if base == "lerp":
            s, e, w = V(args[0]), V(args[1]), V(args[2])
            return {0: _add(s, _mul(w, _add(e, s, sub=True)))}
        if base == "pow":
            if isinstance(args[0], torch.Tensor) and not isinstance(args[1], torch.Tensor):
                a, e = V(args[0]), float(args[1])
                if e == int(e) and abs(e) <= 64:
                    r = run.const(1.0, a.shape)
                    r = _Val(r.rp, r.rq, r.fl, a.sym, a.kinds, a.tags)
                    for _ in range(int(abs(e))):
                        r = _mul(r, a)
                    return {0: _recip(r) if e < 0 else r}
                if e in (0.5, -0.5):
                    s = _sqrt(run, a)
                    return {0: s if e > 0 else _recip(s)}
            return {0: run.opaque(oshape, "pow with a tensor or fractional exponent",
                                  [V(x) for x in args[:2]])}
        if base == "exp":
            return {0: _exp(run, V(args[0]))}
        if base == "exp2":
            return {0: _exp(run, _scale(V(args[0]), math.log(2)))}
        if base == "expm1":
            return {0: _add(_exp(run, V(args[0])), run.const(1.0), sub=True)}
        if base == "sigmoid":
            a = V(args[0])
            return {0: _recip(_add(run.const(1.0), _exp(run, _neg(a))))}
        if base == "tanh":
            e2 = _exp(run, _scale(V(args[0]), 2))
            return {0: _mul(_add(e2, run.const(1.0), sub=True),
                            _recip(_add(e2, run.const(1.0))))}
        if base == "silu":
            a = V(args[0])
            return {0: _mul(a, _recip(_add(run.const(1.0), _exp(run, _neg(a)))))}
        if base == "gelu":
            a = V(args[0])
            approx = _arg(args, kwargs, 1, "approximate", "none")
            if approx == "tanh":
                kbeta = math.sqrt(2.0) * (2.0 / math.sqrt(math.pi)) * 0.5
                inner = _scale(_add(a, _scale(_mul(_mul(a, a), a), 0.044715)), kbeta)
                e2 = _exp(run, _scale(inner, 2))
                th = _mul(_add(e2, run.const(1.0), sub=True), _recip(_add(e2, run.const(1.0))))
                return {0: _scale(_mul(a, _add(run.const(1.0), th)), 0.5)}
            er = _uf(run, "erf", _scale(a, 0.7071067811865476))
            return {0: _scale(_mul(a, _add(run.const(1.0), er)), 0.5)}
        if base in ("sqrt", "rsqrt"):
            s = _sqrt(run, V(args[0]))
            return {0: s if base == "sqrt" else _recip(s)}
        if base in ("log", "erf", "log1p", "log2", "log10", "sin", "cos", "tan", "atan",
                    "asin", "acos", "sinh", "cosh", "asinh", "acosh", "atanh", "erfinv", "erfc",
                    "lgamma", "digamma", "softplus", "mish"):
            return {0: _uf(run, base, V(args[0]))}

        # reductions
        if base in ("sum",):
            dims = _arg(args, kwargs, 1, "dim", None)
            return {0: _sum(V(args[0]), dims, bool(_arg(args, kwargs, 2, "keepdim", False)))}
        if base == "mean":
            dims = _arg(args, kwargs, 1, "dim", None)
            return {0: _mean(V(args[0]), dims, bool(_arg(args, kwargs, 2, "keepdim", False)))}
        if base in ("var", "var_mean", "std", "std_mean"):
            a = V(args[0])
            dims = _arg(args, kwargs, 1, "dim", None)
            corr = kwargs.get("correction", None)
            if corr is None:
                corr = 1 if kwargs.get("unbiased", True) else 0
            keep = bool(kwargs.get("keepdim", False))
            d = list(range(a.rp.dim())) if dims is None else ([dims] if isinstance(dims, int)
                                                               else list(dims))
            n = 1
            for x in d:
                n *= a.rp.shape[x]
            mu = _mean(a, d, True)
            dev = _add(a, mu, sub=True)
            var = _scale(_sum(_mul(dev, dev), d, keep), Fraction(1, n - corr))
            r = var if base.startswith("var") else _sqrt(run, var)
            mu_out = _mean(a, d, keep)
            return {0: r, 1: mu_out} if base.endswith("_mean") else {0: r}
        if base == "cumsum":
            a = V(args[0])
            d = _arg(args, kwargs, 1, "dim")
            if a.rp.shape[d] >= (1 << 31) if a.rp.dim() else False:
                raise _Abort("cumsum too long")
            fl = torch.where(a.fl != FIN, torch.full_like(a.fl, OPAQUE), a.fl)
            fl = fl.cummax(d).values if a.rp.dim() else fl
            return {0: _Val(a.rp.cumsum(d) % P, a.rq.cumsum(d) % Q, fl, a.sym, a.kinds, a.tags)}
        if base == "prod":
            a = V(args[0])
            d = _arg(args, kwargs, 1, "dim", None)
            keep = bool(_arg(args, kwargs, 2, "keepdim", False))
            vals = a.rp, a.rq
            if d is None:
                rp, rq = vals[0].reshape(-1), vals[1].reshape(-1)
                accp, accq = torch.tensor(1), torch.tensor(1)
                for i in range(rp.numel()):
                    accp, accq = accp * rp[i] % P, accq * rq[i] % Q
                fl = torch.tensor(OPAQUE if bool((a.fl != FIN).any()) else FIN, dtype=torch.int8)
                return {0: _Val(accp, accq, fl, a.sym, a.kinds, a.tags)}
            return {0: run.opaque(oshape, "prod over a dim", [a])}

        # contractions
        if base in ("mm", "bmm", "matmul", "dot", "mv", "vdot", "inner"):
            return {0: _matmul(run, V(args[0]), V(args[1]))}
        if base in ("addmm", "baddbmm", "addmv", "addbmm"):
            bias, a, b = V(args[0]), V(args[1]), V(args[2])
            beta = _arg(args, kwargs, 3, "beta", 1)
            alpha = _arg(args, kwargs, 4, "alpha", 1)
            if base == "addbmm":
                prod = _sum(_matmul(run, a, b), [0], False)
            else:
                prod = _matmul(run, a, b)
            if alpha != 1:
                prod = _mul(prod, run.const(alpha))
            if beta == 0:
                return {0: prod}
            if beta != 1:
                bias = _mul(bias, run.const(beta))
            return {0: _add(prod, bias)}
        if base in ("convolution", "_convolution", "conv2d", "conv1d", "conv3d"):
            x, w = args[0], args[1]
            bias = _arg(args, kwargs, 2, "bias")
            rest = list(args[3:])
            if base == "_convolution":
                rest = rest[:6]
            xv, wv = V(x), V(w)

            def conv(a, b, _rest=rest):
                if base in ("convolution", "_convolution"):
                    return torch.ops.aten.convolution(a, b, None, *_rest[:6])
                return getattr(torch.nn.functional, base)(a, b, None, *_rest)
            k = int(np.prod(w.shape[1:]))
            if base in ("convolution", "_convolution") and rest[3]:  # transposed
                k = int(w.shape[0] * np.prod(w.shape[2:]))
            r = _matmul(run, xv, wv, op=conv, k=k)
            if bias is not None:
                bv = V(bias)
                shp = [1, -1] + [1] * (r.rp.dim() - 2)
                bv = _Val(bv.rp.reshape(shp), bv.rq.reshape(shp), bv.fl.reshape(shp), bv.sym,
                          bv.kinds, bv.tags)
                r = _add(r, bv)
            return {0: r}

        # normalization, softmax, attention
        if base in ("_softmax", "softmax"):
            return {0: _softmax(run, V(args[0]), args[1])}
        if base == "native_layer_norm":
            x = V(args[0])
            nshape = args[1]
            w = args[2]
            b = args[3]
            eps = args[4]
            d = list(range(x.rp.dim() - len(nshape), x.rp.dim()))
            n = int(np.prod(nshape))
            mu = _mean(x, d, True)
            dev = _add(x, mu, sub=True)
            var = _scale(_sum(_mul(dev, dev), d, True), Fraction(1, n))
            rstd = _recip(_sqrt(run, _add(var, run.const(eps))))
            y = _mul(dev, rstd)
            if w is not None:
                y = _mul(y, V(w))
            if b is not None:
                y = _add(y, V(b))
            return {0: y, 1: mu, 2: rstd}
        if base in ("native_batch_norm", "_native_batch_norm_legit",
                    "_native_batch_norm_legit_no_training"):
            x = V(args[0])
            w, b = args[1], args[2]
            if base == "_native_batch_norm_legit_no_training":
                rm, rv, training, eps = args[3], args[4], False, args[6]
            elif len(args) == 8:
                rm, rv, training, eps = args[3], args[4], bool(args[5]), args[7]
            else:  # _native_batch_norm_legit without running stats
                rm, rv, training, eps = None, None, True, args[6]
            shp = [1, -1] + [1] * (x.rp.dim() - 2)

            def ch(v):
                return _Val(v.rp.reshape(shp), v.rq.reshape(shp), v.fl.reshape(shp), v.sym,
                            v.kinds, v.tags)
            d = [0] + list(range(2, x.rp.dim()))
            if training or rm is None:
                n = int(np.prod([x.rp.shape[i] for i in d]))
                mu = _mean(x, d, True)
                dev = _add(x, mu, sub=True)
                var = _scale(_sum(_mul(dev, dev), d, True), Fraction(1, n))
            else:
                mu, var = ch(V(rm)), ch(V(rv))
                dev = _add(x, mu, sub=True)
            rstd = _recip(_sqrt(run, _add(var, run.const(eps))))
            y = _mul(dev, rstd)
            if w is not None:
                y = _mul(y, ch(V(w)))
            if b is not None:
                y = _add(y, ch(V(b)))
            return {0: y}
        if base == "native_group_norm":
            x = V(args[0])
            w, b = args[1], args[2]
            n_, c_, hw, groups, eps = args[3], args[4], args[5], args[6], args[7]
            shape = tuple(x.rp.shape)
            gshape = (n_, groups, (c_ // groups) * hw)
            xg = _Val(x.rp.reshape(gshape), x.rq.reshape(gshape), x.fl.reshape(gshape), x.sym,
                      x.kinds, x.tags)
            mu = _mean(xg, [2], True)
            dev = _add(xg, mu, sub=True)
            var = _scale(_sum(_mul(dev, dev), [2], True), Fraction(1, gshape[2]))
            y = _mul(dev, _recip(_sqrt(run, _add(var, run.const(eps)))))
            y = _Val(y.rp.reshape(shape), y.rq.reshape(shape), y.fl.reshape(shape), y.sym,
                     y.kinds, y.tags)
            shp = [1, -1] + [1] * (len(shape) - 2)
            for t, f in ((w, _mul), (b, _add)):
                if t is not None:
                    v = V(t)
                    y = f(y, _Val(v.rp.reshape(shp), v.rq.reshape(shp), v.fl.reshape(shp), v.sym,
                                  v.kinds, v.tags))
            return {0: y}
        if base in ("_scaled_dot_product_flash_attention_for_cpu",
                    "_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
                    "_scaled_dot_product_cudnn_attention", "scaled_dot_product_attention",
                    "_scaled_dot_product_attention_math"):
            q, k_, v = args[0], args[1], args[2]
            causal = bool(kwargs.get("is_causal", False))
            mask = kwargs.get("attn_mask", None)
            dropout = float(kwargs.get("dropout_p", 0.0))
            if base in ("_scaled_dot_product_flash_attention_for_cpu",):
                dropout = float(_arg(args, kwargs, 3, "dropout_p", 0.0))
                causal = bool(_arg(args, kwargs, 4, "is_causal", False))
                mask = kwargs.get("attn_mask", None)
            elif base == "_scaled_dot_product_flash_attention":
                dropout = float(_arg(args, kwargs, 3, "dropout_p", 0.0))
                causal = bool(_arg(args, kwargs, 4, "is_causal", False))
            elif base == "_scaled_dot_product_efficient_attention":
                mask = _arg(args, kwargs, 3, "attn_bias", None)
                dropout = float(_arg(args, kwargs, 5, "dropout_p", 0.0))
                causal = bool(_arg(args, kwargs, 6, "is_causal", False))
            elif base == "scaled_dot_product_attention":
                mask = _arg(args, kwargs, 3, "attn_mask", None)
                dropout = float(_arg(args, kwargs, 4, "dropout_p", 0.0))
                causal = bool(_arg(args, kwargs, 5, "is_causal", False))
            if dropout:
                return None
            scale = kwargs.get("scale", None)
            if scale is None:
                scale = 1.0 / math.sqrt(q.shape[-1])
            qv, kv, vv = V(q), V(k_), V(v)
            kt = _Val(kv.rp.transpose(-1, -2), kv.rq.transpose(-1, -2), kv.fl.transpose(-1, -2),
                      kv.sym, kv.kinds, kv.tags)
            s = _mul(_matmul(run, qv, kt), run.const(scale))
            L, S = q.shape[-2], k_.shape[-2]
            if causal:
                keep = torch.ones(L, S, dtype=torch.bool).tril()
                s = _Val(s.rp, s.rq, torch.where(keep, s.fl, torch.full_like(s.fl, NEG)), s.sym,
                         s.kinds, s.tags)
            if mask is not None:
                if mask.dtype == torch.bool:
                    mk = mask.cpu()
                    s = _Val(s.rp, s.rq, torch.where(mk, s.fl, torch.full_like(s.fl, NEG)),
                             s.sym, s.kinds, s.tags)
                else:
                    s = _add(s, V(mask))
            p = _softmax(run, s, -1)
            o = _matmul(run, p, vv)
            return {0: o}

        # selections: uninterpreted, a keyed hash of the operands (the same call on the same
        # values gives the same value; max and min are symmetric in their two operands)
        if base in _SELECT_OPS:
            vals = [V(x) for x in args if isinstance(x, torch.Tensor) and x.is_floating_point()]
            if not any(v.sym for v in vals):
                return None
            h = run.sel_oracle
            reduce = base in ("amax", "amin") or (base in ("max", "min") and len(vals) == 1)
            if reduce:
                a = vals[0]
                nm = "max" if base in ("amax", "max") else "min"
                d = _arg(args, kwargs, 1, "dim", None)
                d = list(range(a.rp.dim())) if d is None or (isinstance(d, (list, tuple))
                                                             and len(d) == 0) else \
                    ([d] if isinstance(d, int) else list(d))
                keep = bool(_arg(args, kwargs, 2, "keepdim", False))
                hp, hq = h(nm, a.rp, a.rq if "noq" not in a.tags else torch.zeros_like(a.rq))
                skip = a.fl == (NEG if nm == "max" else POS)
                hp = torch.where(skip, torch.zeros_like(hp), hp)
                hq = torch.where(skip, torch.zeros_like(hq), hq)
                rp = hp.sum(d, keepdim=keep) % P
                rq = hq.sum(d, keepdim=keep) % Q
                allskip = skip.all(d[0], keepdim=keep) if len(d) == 1 else \
                    skip.to(torch.int8).amin(d, keepdim=keep).bool()
                other = (a.fl != FIN) & ~skip
                anybad = other.any(d[0], keepdim=keep) if len(d) == 1 else \
                    other.to(torch.int8).amax(d, keepdim=keep).bool()
                fl = torch.where(allskip, torch.full(rp.shape, NEG if nm == "max" else POS,
                                                     dtype=torch.int8),
                                 torch.where(anybad, torch.full(rp.shape, OPAQUE,
                                                                dtype=torch.int8),
                                             torch.zeros(rp.shape, dtype=torch.int8)))
                return {0: _Val(rp, rq, fl, a.sym, a.kinds, a.tags | {"select"})}
            if sum(o.is_floating_point() for o in outs) != 1:
                return {i: run.opaque(tuple(o.shape), base, vals) for i, o in enumerate(outs)
                        if o.is_floating_point()}
            canon = {"relu": "clamp_min", "clip": "clamp", "fmax": "maximum", "max": "maximum",
                     "fmin": "minimum", "min": "minimum", "sgn": "sign"}
            nm = canon.get(base, base)
            ops = []
            for x in (list(args) + ([0.0] if base == "relu" else [])):
                if isinstance(x, torch.Tensor):
                    ops.append(V(x) if x.is_floating_point() else V(x))
                elif isinstance(x, (int, float)) and not isinstance(x, bool):
                    ops.append(run.const(x))
                elif x is None:
                    ops.append(run.const(12345.0))
                else:
                    ops.append(run.const(float(hash(str(x)) % 1000003)))
            shp = torch.broadcast_shapes(*[o.rp.shape for o in ops])
            if tuple(shp) != oshape:  # not elementwise (pooling, sorting): unmodeled
                return {i: run.opaque(tuple(o.shape), base, vals) for i, o in enumerate(outs)
                        if o.is_floating_point()}
            ops = [_Val(o.rp.broadcast_to(shp), o.rq.broadcast_to(shp), o.fl.broadcast_to(shp),
                        o.sym, o.kinds, o.tags) for o in ops]
            noq = any("noq" in o.tags for o in ops)

            def hh(name, o):
                return h(name, o.rp, o.rq if not noq else torch.zeros_like(o.rq))
            if nm in ("maximum", "minimum") and len(ops) == 2:
                a, b = ops
                pa, qa = hh(nm, a)
                pb, qb = hh(nm, b)
                rp, rq = (pa + pb) % P, (qa + qb) % Q
                ident = NEG if nm == "maximum" else POS
                rp = torch.where(a.fl == ident, b.rp, torch.where(b.fl == ident, a.rp, rp))
                rq = torch.where(a.fl == ident, b.rq, torch.where(b.fl == ident, a.rq, rq))
                fl = torch.where(a.fl == ident, b.fl, torch.where(b.fl == ident, a.fl, torch.where(
                    (a.fl != FIN) | (b.fl != FIN), torch.full_like(a.fl, OPAQUE),
                    torch.zeros_like(a.fl))))
            else:
                rp, rq = hh(nm, ops[0])
                for i, o in enumerate(ops[1:]):
                    rp, rq = hh(f"{nm}#{i + 1}", _Val((rp + o.rp) % P, (rq + o.rq) % Q, o.fl,
                                                       o.sym, o.kinds, o.tags))
                bad = torch.zeros(shp, dtype=torch.bool)
                for o in ops:
                    bad |= o.fl != FIN
                fl = torch.where(bad, torch.full(shp, OPAQUE, dtype=torch.int8),
                                 torch.zeros(shp, dtype=torch.int8))
            sym, kinds, tags = _merge(ops)
            return {0: _Val(rp, rq, fl.to(torch.int8), sym, kinds, tags | {"select"})}

        # masked writes and selection by a concrete condition
        if base == "masked_fill":
            x = V(args[0])
            mask = args[1]
            if _key(mask) in run.tainted:
                return {0: run.opaque(oshape, "masked_fill with a mask computed from floats",
                                      [x])}
            c = V(args[2]) if isinstance(args[2], torch.Tensor) else run.const(args[2])
            mk = mask.cpu()
            return {0: _Val(*(torch.where(mk, cc, xx) for cc, xx in ((c.rp, x.rp), (c.rq, x.rq),
                                                                      (c.fl, x.fl))),
                            *_merge([x, c]))}
        if base == "where":
            cond = args[0]
            if _key(cond) in run.tainted:
                return {0: run.opaque(oshape, "where with a condition computed from floats",
                                      [V(args[1]), V(args[2])])}
            a, b = V(args[1]), V(args[2])
            ck = cond.cpu()
            return {0: _Val(*(torch.where(ck, aa, bb) for aa, bb in ((a.rp, b.rp), (a.rq, b.rq),
                                                                      (a.fl, b.fl))),
                            *_merge([a, b]))}
        if base == "constant_pad_nd":
            x = V(args[0])
            pad = args[1]
            c = run.const(_arg(args, kwargs, 2, "value", 0))
            F = torch.nn.functional
            return {0: _Val(F.pad(x.rp, pad, value=int(c.rp)), F.pad(x.rq, pad, value=int(c.rq)),
                            F.pad(x.fl, pad, value=int(c.fl)), x.sym, x.kinds, x.tags)}
        if base in ("index_add", "scatter_add", "index_put", "_index_put_impl", "index_put_",
                    "_index_put_impl_", "scatter", "index_fill", "index_copy",
                    "masked_scatter") or base in _MOVE_OPS:
            return self._move(func, name, base, args, kwargs, pre, outs, V)
        return None

    def _move(self, func, name, base, args, kwargs, pre, outs, V):
        """Run the op itself on the residues and on the flags (int64 and int8 tensors)."""
        run = self.run
        ints = [x for x in tree_flatten((args, kwargs))[0]
                if isinstance(x, torch.Tensor) and not x.is_floating_point()]
        if any(_key(x) in run.tainted for x in ints):
            return {i: run.opaque(tuple(o.shape), f"{base} with indices computed from floats",
                                  list(pre.values())) for i, o in enumerate(outs)
                    if o.is_floating_point()}
        accumulate = base in ("index_add", "scatter_add") or bool(kwargs.get("accumulate",
                              (len(args) > 3 and base in ("index_put", "_index_put_impl")
                               and bool(args[3]))))

        def sub(comp):
            def f(x):
                if isinstance(x, torch.Tensor):
                    if x.is_floating_point():
                        v = V(x)
                        return getattr(v, comp)
                    return x.cpu()
                if isinstance(x, torch.device):
                    return torch.device("cpu")
                return x
            a2 = [[f(y) for y in x] if isinstance(x, (list, tuple)) else f(x) for x in args]
            k2 = {k: f(v) for k, v in kwargs.items() if k not in ("dtype", "device", "layout",
                                                                   "pin_memory",
                                                                   "memory_format")}
            fn = func
            if base.endswith("_") or name.endswith("_"):
                a2[0] = a2[0].clone()
            return fn(*a2, **k2)
        rp, rq, fl = sub("rp"), sub("rq"), sub("fl")
        floats = [V(x) for x in tree_flatten((args, kwargs))[0]
                  if isinstance(x, torch.Tensor) and x.is_floating_point()]
        sym, kinds, tags = _merge(floats)
        if isinstance(rp, torch.Tensor):
            rp, rq, fl = [rp], [rq], [fl]
        res = {}
        for i, (a, b, c) in enumerate(zip(rp, rq, fl)):
            if accumulate:
                a, b = a % P, b % Q
                c = torch.where(c != FIN, torch.full_like(c, OPAQUE), c)
            res[i] = _Val(a, b, c, sym, kinds, tags)
        return res


# ----------------------------------------------------------------------------- the check


@dataclass
class EquivResult:
    verdict: str
    reason: str
    seconds: float
    code: str
    trials: int = 0
    witness: Optional[Dict[str, Any]] = None
    detail: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        d = {"verdict": self.verdict, "code": self.code, "reason": self.reason,
             "seconds": round(self.seconds, 4), "trials": self.trials, "modulus": P}
        if self.witness is not None:
            d["witness"] = self.witness
        if self.detail:
            d["detail"] = self.detail
        return d


CODE = {NOT_EQUIVALENT: "TS1570", EQUIVALENT: "TS1571", UNKNOWN: "TS1572"}


def _outputs(o) -> List[torch.Tensor]:
    return [t for t in tree_flatten(o)[0] if isinstance(t, torch.Tensor)]


def _clone_inputs(inputs):
    return tuple(t.detach().clone() if isinstance(t, torch.Tensor) else t for t in inputs)


def _module_leaves(fn) -> Dict[str, torch.Tensor]:
    if isinstance(fn, torch.nn.Module):
        d = dict(fn.named_parameters())
        d.update(dict(fn.named_buffers()))
        return {k: v for k, v in d.items() if v.is_floating_point()}
    return {}


def _shadow_run(fn, inputs, seed: int, sel_seed: int, oracle: _Oracle, deadline: float,
                leaf_keys: Dict[str, str]):
    run = _Run(seed, sel_seed, oracle, deadline)
    _CUR["oracle"] = oracle
    ins = _clone_inputs(inputs)
    for i, t in enumerate(ins):
        if isinstance(t, torch.Tensor) and t.is_floating_point() and t.numel():
            run.register_leaf(t, f"input {i}")
    for name, p in _module_leaves(fn).items():
        if name in leaf_keys:
            run.register_leaf(p, leaf_keys[name])
    with torch.no_grad(), _Mode(run):
        out = fn(*ins)
    outs = _outputs(out)
    vals = []
    for o in outs:
        if o.is_floating_point():
            v = run.read(o) if _key(o) in run.shadows else None
            if v is None:  # a constant output
                rp, rq, fl = _const_tensor(o, oracle)
                s = tuple(o.shape)
                v = _Val(rp.reshape(s), rq.reshape(s), fl.reshape(s), False, frozenset(),
                         frozenset())
        else:
            v = None
        vals.append(v)
    return outs, vals, run


def _leaf_keys(reference, candidate) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Parameters of the two modules that are the same tensor values under the same name are the
    same symbols; others are constants."""
    from .kernel.verify import to_host_f64      # MPS: to the CPU first, then widened (docs/METAL.md)
    rl, cl = _module_leaves(reference), _module_leaves(candidate)
    rk = {n: f"param {n}" for n in rl}
    ck = {}
    for n, t in cl.items():
        r = rl.get(n)
        if r is not None and r.shape == t.shape and torch.equal(to_host_f64(r), to_host_f64(t)):
            ck[n] = f"param {n}"
    return rk, ck


def check_equivalence(reference: Callable, candidate: Callable, inputs: Sequence, *,
                      seed: int = 0, trials: int = 1, budget_s: float = 60.0,
                      max_elements: int = MAX_ELEMENTS, max_macs: int = MAX_MACS) -> EquivResult:
    """Exact arithmetic equivalence of candidate and reference on the shapes of `inputs`."""
    t0 = time.perf_counter()
    inputs = tuple(inputs) if not isinstance(inputs, torch.Tensor) else (inputs,)
    try:
        rk, ck = _leaf_keys(reference, candidate)
    except Exception:
        rk, ck = {}, {}
    done = 0
    retries = 0
    s = seed
    detail: Dict[str, Any] = {}
    deadline = t0 + budget_s
    _CUR["max_elements"], _CUR["max_macs"] = max_elements, max_macs
    n_in = sum(t.numel() for t in inputs if isinstance(t, torch.Tensor))
    n_in += sum(t.numel() for m in (reference, candidate) for t in _module_leaves(m).values())
    if n_in * 4 > max_elements:
        return _res(UNKNOWN, f"too large for the exact check: {n_in} input and parameter "
                             f"elements", t0, 0, None, detail)
    while done < trials:
        if time.perf_counter() - t0 > budget_s:
            return _res(UNKNOWN, f"time budget of {budget_s:.0f} s spent", t0, done, None, detail)
        oracle = _Oracle(0xA5A5 + 7919 * s)
        try:
            ro, rv, rrun = _shadow_run(reference, inputs, s, 10 * s + 1, oracle, deadline, rk)
            co, cv, crun = _shadow_run(candidate, inputs, s, 10 * s + 1, oracle, deadline, ck)
        except _ZeroInverse:
            retries += 1
            s += 1
            if retries > 3:
                return _res(UNKNOWN, "a divisor was zero at every random point tried", t0, done,
                            None, detail)
            continue
        except _Abort as exc:
            return _res(UNKNOWN, f"too large for the exact check: {exc}", t0, done, None, detail)
        except Exception as exc:
            return _res(UNKNOWN, f"a kernel raised under the shadow run ({type(exc).__name__}: "
                                 f"{str(exc)[:200]})", t0, done, None, detail)
        if len(ro) != len(co):
            return _res(NOT_EQUIVALENT, f"the reference returns {len(ro)} tensors, the candidate "
                                        f"{len(co)}", t0, done + 1, None, detail)
        for i, (a, b) in enumerate(zip(ro, co)):
            if tuple(a.shape) != tuple(b.shape):
                return _res(NOT_EQUIVALENT, f"output {i}: shape {tuple(b.shape)} where the "
                                            f"reference gives {tuple(a.shape)}", t0, done + 1,
                            None, detail)
        done += 1
        verdict, reason, witness, info = _compare(ro, co, rv, cv, None, None, rrun, crun, s)
        # Selections are uninterpreted: where the two differ, a second run with another key
        # for them shows which differing elements depend on one (left out: not a proof).
        if verdict == NOT_EQUIVALENT and any(v is not None and "select" in v.tags
                                             for v in rv + cv):
            try:
                _, rv2, _ = _shadow_run(reference, inputs, s, 10 * s + 3, oracle, deadline, rk)
                _, cv2, _ = _shadow_run(candidate, inputs, s, 10 * s + 3, oracle, deadline, ck)
            except (_ZeroInverse, _Abort) as exc:
                return _res(UNKNOWN, f"outputs differ where a selection may decide "
                                     f"({type(exc).__name__})", t0, done, None, detail)
            dep_r = [None if a is None else _differ(a, b) for a, b in zip(rv, rv2)]
            dep_c = [None if a is None else _differ(a, b) for a, b in zip(cv, cv2)]
            verdict, reason, witness, info = _compare(ro, co, rv, cv, dep_r, dep_c, rrun, crun,
                                                      s)
        detail.update(info)
        if verdict == NOT_EQUIVALENT:
            return _res(NOT_EQUIVALENT, reason, t0, done, witness, detail)
        if verdict == UNKNOWN:
            return _res(UNKNOWN, reason, t0, done, None, detail)
        s += 1
    return _res(EQUIVALENT, f"every output element agrees at {done} random point(s) modulo "
                            f"{P} (a wrong rational function of degree d agrees with probability "
                            f"at most d/{P} per element)", t0, done, None, detail)


def _res(verdict, reason, t0, trials, witness, detail):
    return EquivResult(verdict, reason, time.perf_counter() - t0, CODE[verdict], trials, witness,
                       detail)


def _differ(a: _Val, b: _Val) -> torch.Tensor:
    d = (a.rp != b.rp) | (a.fl != b.fl)
    if "noq" not in a.tags and "noq" not in b.tags:
        d = d | (a.rq != b.rq)
    return d


def _compare(ro, co, rv, cv, dep_r, dep_c, rrun: _Run, crun: _Run, seed):
    bad_total = 0
    n_total = 0
    why = set()
    first = None
    kinds_r, kinds_c = set(), set()
    random_tag = False
    for i, (a, b) in enumerate(zip(rv, cv)):
        if a is None or b is None:
            if not torch.equal(ro[i].cpu(), co[i].cpu()):
                return NOT_EQUIVALENT, f"integer output {i} differs", {"output": i}, {}
            continue
        valid = (a.fl < UNDEF) & (b.fl < UNDEF)
        diff = valid & _differ(a, b)
        dep = torch.zeros_like(diff)
        for dd in (dep_r, dep_c):
            if dd is not None and dd[i] is not None:
                dep |= dd[i]
        seldiff = diff & dep
        diff &= ~dep
        valid &= ~seldiff
        n_total += valid.numel()
        bad_total += int((~valid).sum())
        if bool((~valid).any()):
            if bool(((a.fl == UNDEF) | (b.fl == UNDEF)).any()):
                why.add("values written outside any ATen op (a custom kernel launch, or memory "
                        "never written)")
            if bool(((a.fl == OPAQUE) | (b.fl == OPAQUE)).any()):
                why.add("unmodeled: " + ", ".join(sorted(set(rrun.unmodeled) |
                                                            set(crun.unmodeled)))[:300])
            if bool(seldiff.any()):
                why.add("the outputs differ only where a max, min, clamp or other selection "
                        "decides (selections are uninterpreted: not a proof)")
        kinds_r |= set(a.kinds)
        kinds_c |= set(b.kinds)
        random_tag = random_tag or crun.random or rrun.random
        if first is None and bool(diff.any()):
            idx = tuple(int(x) for x in diff.nonzero()[0].tolist())
            n_diff = int(diff.sum())
            ref_v = ro[i].detach().cpu().double()[idx].item() if ro[i].dim() else \
                ro[i].detach().cpu().double().item()
            cand_v = co[i].detach().cpu().double()[idx].item() if co[i].dim() else \
                co[i].detach().cpu().double().item()
            first = {"output": i, "element": list(idx), "elements_differing": n_diff,
                     "elements": int(valid.numel()), "seed": seed, "modulus": P,
                     "reference_residue": int(a.rp[idx]), "candidate_residue": int(b.rp[idx]),
                     "reference_value": ref_v, "candidate_value": cand_v}
    info = {"elements_checked": n_total - bad_total, "elements_left_out": bad_total}
    leaks = sorted(set(rrun.leaks) | set(crun.leaks))
    if leaks:  # Python control flow or constants may depend on the data
        return (UNKNOWN, "a value computed from the inputs is read back into Python ("
                + ", ".join(leaks) + "): the trace may depend on the data", None, info)
    if first is not None:
        if kinds_r != kinds_c:
            return (UNKNOWN, "outputs differ, but the two use different unmodeled functions "
                             f"({sorted(kinds_r)} against {sorted(kinds_c)})", None, info)
        msg = (f"output {first['output']} element {tuple(first['element'])} differs in exact "
               f"arithmetic ({first['elements_differing']} of {first['elements']} elements): "
               f"the candidate computes another function, not a rounding of the same one")
        if random_tag:
            msg += " (on this run: the kernel draws random numbers)"
        return NOT_EQUIVALENT, msg, first, info
    if bad_total:
        return UNKNOWN, "; ".join(sorted(why)) or "some elements could not be checked", None, info
    if random_tag:
        return UNKNOWN, "the kernel draws random numbers", None, info
    return EQUIVALENT, "", None, info
