"""Fixed point encoding for the integer gradient all reduce (docs/DISTRIBUTED.md).

A float sum depends on the order of its additions, so a gradient summed over ranks in float has bits
that depend on the world size, the bucket split and the collective's algorithm. An integer sum does
not: int64 addition is associative and commutative (it is exact while no partial sum leaves the int64
range, and wraps the same way in every order if one did). This module turns every summand into an
int64 on a grid that every rank agrees on, and turns the exact integer sum back into a float.

The grid. The flat values of every tensor are cut into scale blocks of ``block`` entries, counted from
the start of each tensor (so the blocks depend on the tensor shapes only, never on how tensors are
grouped into communication buckets). Each block b gets one exponent ``e_b``: the largest frexp
exponent of ``|x|`` over that block in every summand of every rank (``|x| < 2**e_b``). The maximum is
exact and order free, so one MAX all reduce of the exponent vector gives every rank the same ``e_b``.
With ``n`` summands in total (the units of the global batch, the same for every world size) and
``c = ceil(log2 n)``, block b's shift is

    s_b = 62 - c - e_b

and a summand ``x`` encodes as ``q = round_half_even(x * 2**s_b)`` (exact float64 arithmetic: a float32,
float16 or bfloat16 value times a power of two is exact in float64, and the rounding is the only
lossy step).

Headroom lemma (the reason no sum overflows). ``|x| < 2**e_b`` gives ``|x * 2**s_b| < 2**(62 - c)``, so
``|q| <= 2**(62 - c)`` after rounding, and any partial sum of at most ``n <= 2**c`` such values has
``|S| <= 2**62 < 2**63``. Every partial sum, in every order, fits in int64. ``n`` above ``2**MAX_C`` is
refused (TS1941): the grid would keep fewer than ``62 - MAX_C`` bits below the block maximum.

Error bound. Each summand moves by at most ``2**(-s_b - 1)`` when it is rounded onto the grid, so the
decoded sum differs from the exact real sum of the float summands by at most ``n * 2**(-s_b - 1)``
plus the final rounding to the output dtype (``error_bound``). Relative to the block maximum that is
``2**(c - 63) * n``, about ``2**-52`` for n = 512: far below float32 resolution for entries near the
block maximum. An entry ``2**k`` times smaller than its block maximum keeps ``62 - c - k`` bits, so an
entry more than about ``2**(38 - c)`` times smaller than its block's largest value is rounded more
coarsely than its own float32 spacing (still deterministic, still within the bound).

A non finite summand gives its block the exponent ``NONFINITE``; after the MAX reduce every rank sees
it and raises TS1940 together, so no rank waits in a collective its peer never starts.

Written from the definitions above (the E3SM and AMBER fixed point sums are the prior art for the
idea); no code from another project is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import torch

from . import gridkernels as _gk

DEFAULT_BLOCK = 1024
NONFINITE = 1 << 30   # the exponent of a block that holds an inf or a nan
ZERO = -(1 << 30)     # the exponent of a zero entry and of a block of zeros: below every finite exponent
MAX_C = 24            # at most 2**24 summands: the grid keeps 38 bits below each block maximum
# grid widths: the int64 grid (62 bits below the sign and one carry bit) and the narrow int32 grid (30)
GRID_BITS = {"int64": 62, "int32": 30}
GRID_DTYPE = {"int64": torch.int64, "int32": torch.int32}
MAX_C_INT32 = 8       # at most 256 summands on the int32 grid: it keeps 22 bits below each block maximum
_SUPPORTED = (torch.float32, torch.float16, torch.bfloat16, torch.float64)


class FixedPointError(ValueError):
    """A refusal of the integer all reduce; the message starts with its TS code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass(frozen=True)
class ScalePlan:
    """The scale blocks of a list of tensors: ``sizes[i]`` entries in tensor i, cut every ``block``."""

    sizes: tuple
    block: int = DEFAULT_BLOCK

    def __post_init__(self) -> None:
        if self.block < 1:
            raise FixedPointError("TS1944", f"scale block {self.block}: needs 1 or more entries")

    @staticmethod
    def of(tensors: Sequence[torch.Tensor], block: int = DEFAULT_BLOCK) -> "ScalePlan":
        """The scale plan of these tensors' sizes."""
        return ScalePlan(tuple(int(t.numel()) for t in tensors), int(block))

    @property
    def counts(self) -> List[int]:
        """Scale blocks per tensor."""
        return [-(-n // self.block) for n in self.sizes]

    @property
    def nblocks(self) -> int:
        """Scale blocks in all."""
        return sum(self.counts)

    @property
    def numel(self) -> int:
        """Entries in all."""
        return sum(self.sizes)

    def block_index(self, device: "torch.device | str | None" = None) -> torch.Tensor:
        """For every entry of the concatenated flat tensors, the index of its scale block (int64), on
        ``device`` (default the CPU). Built once per plan and device and reused: treat it as read only."""
        dev = torch.device("cpu" if device is None else device)
        key = (self.sizes, self.block, str(dev))
        got = _INDEX_CACHE.get(key)
        if got is None:
            out, base = [], 0
            for n, k in zip(self.sizes, self.counts):
                out.append(torch.arange(n, dtype=torch.int64, device=dev) // self.block + base)
                base += k
            got = torch.cat(out) if out else torch.zeros(0, dtype=torch.int64, device=dev)
            if len(_INDEX_CACHE) >= 16:
                _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
            _INDEX_CACHE[key] = got
        return got


_INDEX_CACHE: dict = {}


def summand_bits(n: int) -> int:
    """``c = ceil(log2 n)``: the bits of headroom ``n`` summands need (TS1941 past ``2**MAX_C``)."""
    if n < 1:
        raise FixedPointError("TS1944", f"{n} summands: an all reduce needs at least one")
    c = max(0, math.ceil(math.log2(n)))
    if (1 << c) < n:  # float log2 of a huge n
        c += 1
    if c > MAX_C:
        raise FixedPointError("TS1941", f"{n} summands need {c} bits of headroom; the int64 grid allows {MAX_C} "
                                        f"(2**{MAX_C} summands) before it keeps too few bits below each block "
                                        "maximum. Use fewer, larger units")
    return c


def _flat(values: Sequence[torch.Tensor]) -> torch.Tensor:
    for v in values:
        if v.dtype not in _SUPPORTED:
            raise FixedPointError("TS1944", f"dtype {v.dtype}: the integer all reduce sums float64, float32, "
                                            "float16 or bfloat16 values")
    if not values:
        return torch.zeros(0, dtype=torch.float64)
    dev = work_device(values[0].device)
    return torch.cat([v.detach().reshape(-1).to(dev).to(torch.float64) for v in values])


def work_device(device: "torch.device | str") -> torch.device:
    """Where the grid arithmetic runs for values on ``device``: that device itself when it has float64
    and int64 (CUDA, ROCm, the CPU), else the CPU (MPS has no float64; the copy comes before the
    widening). Every step is exact IEEE arithmetic (frexp, a power of two product, round half even,
    int64 sums, one correctly rounded conversion and division), so both places give the same bits;
    tests/test_exact_dp_gpu.py checks it on device."""
    dev = torch.device(device)
    return dev if dev.type in ("cpu", "cuda") else torch.device("cpu")


def block_exponents(values: Sequence[torch.Tensor], plan: ScalePlan) -> torch.Tensor:
    """The exponent of every scale block of one summand (int64, ``|x| < 2**e`` for every x in the
    block; ``ZERO`` for a block of zeros, so a zero summand never coarsens a peer's grid, ``NONFINITE``
    for a block holding an inf or a nan)."""
    flat = _flat(values)
    if flat.numel() != plan.numel:
        raise FixedPointError("TS1942", f"{flat.numel()} entries against a scale plan of {plan.numel}")
    _, e = torch.frexp(flat.abs())
    e = e.to(torch.int64)
    e = torch.where(flat == 0, torch.full_like(e, ZERO), e)
    bad = ~torch.isfinite(flat)
    e = torch.where(bad, torch.full_like(e, NONFINITE), e)
    # the blocks are runs of ``block`` entries from the start of each tensor: a max over a reshape of
    # each tensor's whole blocks and one over its tail (no scatter, which is slow on a device under
    # deterministic algorithms); an empty tensor has no block
    parts, off, b = [], 0, plan.block
    for n in plan.sizes:
        whole = n // b * b
        if whole:
            parts.append(e[off:off + whole].view(-1, b).amax(1))
        if n > whole:
            parts.append(e[off + whole:off + n].amax().reshape(1))
        off += n
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64, device=flat.device)


def check_finite(exps: torch.Tensor, plan: ScalePlan, what: str = "gradient") -> None:
    """TS1940 when any block exponent (after the MAX reduce) marks a non finite summand."""
    bad = (exps >= NONFINITE).nonzero().reshape(-1)
    if bad.numel():
        b = int(bad[0])
        tensor, base = 0, 0
        for i, k in enumerate(plan.counts):
            if b < base + k:
                tensor = i
                break
            base += k
        raise FixedPointError("TS1940", f"a {what} summand holds inf or nan (tensor {tensor}, scale block {b - base}, "
                                        f"{bad.numel()} block(s) in all); the integer all reduce refuses it on every "
                                        "rank")


def _pow2(k: torch.Tensor) -> torch.Tensor:
    """Exact float64 ``2**k`` for integer k in [-1022, 1023], built from the exponent bits."""
    return ((k + 1023) << 52).view(torch.float64)


def shifts(exps: torch.Tensor, summands: int, bits: int = 62) -> torch.Tensor:
    """``s_b = bits - c - e_b`` per block (int64), clamped to [-1022, 1023 - 62] so both ``2**s`` and
    ``2**-s`` are normal float64 powers of two. A finite float64 has ``e_b <= 1024``, so ``s_b >= -986``
    and the lower clamp never moves a shift (a tighter lower clamp would break the headroom lemma for
    float64 values above ``2**(1021 - c)``); only blocks of zeros and float64 values below about
    ``2**-900`` reach the upper clamp.

    ``bits=30`` is the narrow int32 grid (``GRID_BITS["int32"]``): the same lemma with 30 in place of 62
    bounds every partial sum of ``summands`` encoded values by ``2**30 < 2**31``, so an int32 sum is exact
    in any order. It keeps ``30 - c`` bits below each block maximum, so its error bound (``error_bound``
    of the int32 shifts) is ``2**32`` times the int64 grid's; more than ``2**MAX_C_INT32``
    summands is refused (TS1941)."""
    if bits not in GRID_BITS.values():
        raise FixedPointError("TS1944", f"grid bits {bits!r}: {sorted(GRID_BITS.values())}")
    c = summand_bits(summands)
    if bits == GRID_BITS["int32"] and c > MAX_C_INT32:
        raise FixedPointError("TS1941", f"{summands} summands need {c} bits of headroom; the int32 grid allows "
                                        f"{MAX_C_INT32} (2**{MAX_C_INT32} summands) before it keeps fewer than "
                                        f"{30 - MAX_C_INT32} bits below each block maximum. Use the int64 grid "
                                        "or fewer units")
    s = bits - c - exps
    return s.clamp(-1022, 1023 - 62)


def encode(values: Sequence[torch.Tensor], plan: ScalePlan, s: torch.Tensor) -> torch.Tensor:
    """One summand on the grid: ``round_half_even(x * 2**s_b)`` as int64, flat over ``plan``."""
    flat = _flat(values)
    if flat.numel() != plan.numel:
        raise FixedPointError("TS1942", f"{flat.numel()} entries against a scale plan of {plan.numel}")
    scale = _pow2(s.to(flat.device))[plan.block_index(flat.device)]
    return torch.round(flat * scale).to(torch.int64)


def decode(total: torch.Tensor, plan: ScalePlan, s: torch.Tensor, *, divisor: int = 1,
           dtypes: Sequence[torch.dtype] = (), shapes: Sequence[torch.Size] = ()) -> List[torch.Tensor]:
    """The exact integer sum back to floats: ``float64(S) * 2**-s_b / divisor``, rounded to each tensor's
    dtype. ``float64(S)`` rounds to nearest even once ``|S|`` passes ``2**53``; every step is a function of
    the integer sum alone, so equal sums give equal bits."""
    if total.dtype != torch.int64 or total.numel() != plan.numel:
        raise FixedPointError("TS1942", f"an integer sum of {total.numel()} {total.dtype} entries against a scale "
                                        f"plan of {plan.numel} int64")
    dev = work_device(total.device)
    total = total.to(dev)
    x = total.to(torch.float64) * _pow2(-s.to(dev))[plan.block_index(dev)]
    if divisor != 1:
        # a tensor by tensor division: correctly rounded on every device. A Python scalar divisor is
        # not, on CUDA torch multiplies by its rounded reciprocal (-5 / 6 lands one ulp off)
        x = torch.div(x, torch.full_like(x, float(divisor)))
    outs, off = [], 0
    for i, n in enumerate(plan.sizes):
        part = x[off:off + n]
        if dtypes:
            part = part.to(dtypes[i])
        if shapes:
            part = part.reshape(shapes[i])
        outs.append(part)
        off += n
    return outs


def error_bound(plan: ScalePlan, s: torch.Tensor, summands: int) -> torch.Tensor:
    """Per entry bound on ``|integer path sum - exact real sum of the float summands|`` before the
    division and the final rounding to the output dtype: ``n * 2**(-s_b - 1)``."""
    per_block = float(summands) * _pow2(-s - 1)
    return per_block[plan.block_index(per_block.device)]


class PaddedGrid:
    """The scale blocks of ``plan`` laid out in one ``(nblocks, block)`` float64 buffer: tensor i starts
    at block ``sum(counts[:i])``, and the entries after a tensor's last value up to the next block
    boundary are zeros. A zero has the exponent ``ZERO``, below every other, so a block's maximum, its
    shift and every entry's integer equal what ``block_exponents``, ``encode`` and ``decode`` give on
    the flat tensors (tests/test_exact_dp.py checks it); the padding entries encode and sum to 0. Each
    step is then a few kernels over one buffer instead of a few per tensor.

    The buffer is float32 when no value is float64 (``buffer_dtype``): every step widens an entry to
    float64 before its product by ``2**s``, so the integers are those of a float64 buffer at half the
    bytes. On CUDA the block maximum, the encode (with the int64 accumulation of several units) and
    the decode run as one pass Triton kernels (``gridkernels``), elsewhere as torch passes; both give
    the reference functions' bits (tests/test_exact_dp.py, tests/test_exact_dp_gpu.py)."""

    def __init__(self, plan: ScalePlan, device: "torch.device | str") -> None:
        self.plan = plan
        self.device = work_device(device)
        self.block = plan.block
        self.starts, base = [], 0
        for k in plan.counts:
            self.starts.append(base * plan.block)
            base += k
        self.nblocks = base
        self.numel = base * plan.block

    def new(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """A zeroed flat buffer of the padded layout: float64, or float32 when every value it will hold
        is float32, float16 or bfloat16 (``buffer_dtype``)."""
        return torch.zeros(self.numel, dtype=dtype, device=self.device)

    @staticmethod
    def buffer_dtype(dtypes: Sequence[torch.dtype]) -> torch.dtype:
        """The narrowest buffer that holds values of these dtypes exactly: float32 when none is float64
        (float16 and bfloat16 widen to float32 exactly), else float64. Every grid step widens a buffer
        entry to float64 before it multiplies, so a float32 buffer gives the same integers."""
        return torch.float64 if any(d == torch.float64 for d in dtypes) else torch.float32

    def pack(self, values: Sequence[torch.Tensor], out: "torch.Tensor | None" = None,
             dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """The values (float64, float32, float16 or bfloat16; widening is exact) in a buffer of ``dtype``
        (float64, or float32 when no value is float64)."""
        if len(values) != len(self.plan.sizes):
            raise FixedPointError("TS1942", f"{len(values)} tensors against a scale plan of {len(self.plan.sizes)}")
        buf = self.new(dtype) if out is None else out
        for v, st, n in zip(values, self.starts, self.plan.sizes):
            if v.dtype not in _SUPPORTED:
                raise FixedPointError("TS1944", f"dtype {v.dtype}: the integer all reduce sums float64, float32, "
                                                "float16 or bfloat16 values")
            if v.dtype == torch.float64 and buf.dtype != torch.float64:
                raise FixedPointError("TS1944", "a float64 value in a float32 grid buffer would round")
            if v.numel() != n:
                raise FixedPointError("TS1942", f"a tensor of {v.numel()} entries where the plan has {n}")
            if n:
                buf[st:st + n].copy_(v.detach().reshape(-1))
        return buf

    def _fast(self, t: torch.Tensor) -> bool:
        return t.device.type == "cuda" and t.dtype in (torch.float32, torch.float64) and t.is_contiguous() \
            and _gk.available(t.device)

    def exponents(self, buf: torch.Tensor) -> torch.Tensor:
        """``block_exponents`` of the packed summand. The frexp exponent never falls as ``|x|`` grows, so
        a block's largest exponent is the exponent of its largest ``|x|``: one max per block, then
        frexp of ``nblocks`` values. A nan anywhere in a block makes its max nan (amax propagates it),
        an inf makes it inf, so both give ``NONFINITE``; a block of zeros has max 0 and gets ``ZERO``.
        A float32 buffer's maxima widen to float64 before frexp (the max of the widened values is the
        widened max), so float32 subnormals get their float64 exponents."""
        if not self.nblocks:
            return torch.zeros(0, dtype=torch.int64, device=buf.device)
        return self.exponents_of(buf)

    def exponents_of(self, part: torch.Tensor) -> torch.Tensor:
        """``exponents`` of a run of whole blocks of a buffer (a slice starting on a block boundary)."""
        if not part.numel():
            return torch.zeros(0, dtype=torch.int64, device=part.device)
        if self._fast(part):
            m, bad = _gk.block_absmax(part, self.block)
            m = m.to(torch.float64)
        else:
            m = part.view(-1, self.block).abs().amax(1).to(torch.float64)
            bad = ~torch.isfinite(m)
        _, e = torch.frexp(m)
        e = e.to(torch.int64)
        e = torch.where(m == 0, torch.full_like(e, ZERO), e)
        return torch.where(bad, torch.full_like(e, NONFINITE), e)

    def encode_of(self, part: torch.Tensor, s: torch.Tensor, acc: "torch.Tensor | None" = None) -> torch.Tensor:
        """``encode`` of a run of whole blocks, with the shifts of those blocks; with ``acc`` (an int64
        run of the same length) the integers are added into it in place and ``acc`` is returned."""
        s = s.to(part.device)
        if self._fast(part):
            out = torch.empty(part.numel(), dtype=torch.int64, device=part.device) if acc is None else acc
            _gk.encode_into(part, s.contiguous(), out, acc is not None, self.block)
            return out
        q = torch.round(part.view(-1, self.block) * _pow2(s).view(-1, 1)).to(torch.int64).view(-1)
        return q if acc is None else acc.add_(q)

    def encode_rows_of(self, rows: torch.Tensor, s: torch.Tensor, acc: "torch.Tensor | None" = None,
                       first: "torch.Tensor | None" = None) -> torch.Tensor:
        """The int64 sum of ``encode_of`` over ``first`` (optional) and every row of ``rows`` (``(k, n)``,
        each row a run of whole blocks), added into ``acc`` if given; on CUDA one pass over the values.
        Integer addition is exact in any order, so this equals encoding each run and adding."""
        s = s.to(rows.device)
        runs = ([] if first is None else [first]) + list(rows.unbind(0))
        n = rows.shape[1]
        if runs and all(self._fast(r) for r in runs) and rows.stride(1) == 1 and \
                (first is None or first.dtype == rows.dtype):
            out = torch.empty(n, dtype=torch.int64, device=rows.device) if acc is None else acc
            _gk.encode_rows(first, rows, s.contiguous(), out, acc is not None, self.block)
            return out
        out = acc
        for r in runs:
            out = self.encode_of(r, s, out)
        return torch.zeros(n, dtype=torch.int64, device=rows.device) if out is None else out

    def decode_of(self, total: torch.Tensor, s: torch.Tensor, divisor: int = 1,
                  dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """The decode of an integer sum over a run of whole blocks, with those blocks' shifts, rounded
        once from float64 to ``dtype`` (float64 or float32)."""
        total = total.to(self.device)
        s = s.to(self.device)
        if total.device.type == "cuda" and total.is_contiguous() and dtype in (torch.float32, torch.float64) \
                and _gk.available(total.device):
            out = torch.empty(total.numel(), dtype=dtype, device=total.device)
            _gk.decode_into(total, s.contiguous(), out, divisor, self.block)
            return out
        x = total.view(-1, self.block).to(torch.float64) * _pow2(-s).view(-1, 1)
        if divisor != 1:
            x = torch.div(x, torch.full_like(x, float(divisor)))   # correctly rounded (see decode)
        return x.view(-1).to(dtype)

    def encode(self, buf: torch.Tensor, s: torch.Tensor, acc: "torch.Tensor | None" = None) -> torch.Tensor:
        """``encode`` of the packed summand, flat over the padded layout (added into ``acc`` if given)."""
        return self.encode_of(buf, s, acc)

    def decode(self, total: torch.Tensor, s: torch.Tensor, *, divisor: int = 1,
               dtypes: Sequence[torch.dtype] = (), shapes: Sequence[torch.Size] = ()) -> List[torch.Tensor]:
        """``decode`` of a padded integer sum: the same float per entry, the padding dropped."""
        if total.dtype != torch.int64 or total.numel() != self.numel:
            raise FixedPointError("TS1942", f"an integer sum of {total.numel()} {total.dtype} entries against a "
                                            f"padded grid of {self.numel} int64")
        total = total.to(self.device)
        s = s.to(self.device)
        # one rounding from float64 to each tensor's dtype: the buffer is decoded in float32 when float32
        # tensors hold most entries, and every other tensor is decoded again in float64 from its blocks
        narrow = sum(n for d, n in zip(dtypes, self.plan.sizes) if d == torch.float32) * 2 > self.plan.numel \
            if dtypes else False
        x = self.decode_of(total, s, divisor, torch.float32 if narrow else torch.float64)
        outs = []
        for i, (st, n) in enumerate(zip(self.starts, self.plan.sizes)):
            part = x[st:st + n]
            if dtypes and part.dtype != dtypes[i]:
                if part.dtype != torch.float64:
                    b0, nb = st // self.block, -(-n // self.block)
                    part = self.decode_of(total[st:st + nb * self.block], s[b0:b0 + nb], divisor)[:n]
                part = part.to(dtypes[i])
            if shapes:
                part = part.reshape(shapes[i])
            outs.append(part)
        return outs
