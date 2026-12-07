"""Triton kernels for the padded fixed point grid (fixedpoint.PaddedGrid) on a CUDA device.

Each kernel does in one pass over the buffer what the torch reference does in several, with the same
IEEE operations, so the bits are the reference's (tests/test_exact_dp_gpu.py checks every one):

* ``block_absmax``: per scale block the largest ``|x|`` and whether the block holds an inf or a nan.
  The maximum is taken on the bit patterns with the sign bit cleared: for non negative IEEE values the
  unsigned order of the bits is the order of the values, subnormals included (no flush to zero can
  happen, no float compare runs), and every inf or nan pattern lies above the largest finite one, so
  one integer max gives both answers.
* ``encode``: ``q = round_half_even(float64(x) * 2**s_b)`` as int64, written or added into an int64
  total. Widening x to float64 and the product by a power of two are exact; ``rint`` rounds half to
  even like ``torch.round``; the integral float64 converts to int64 exactly.
* ``decode``: ``float64(S) * 2**-s_b``, divided by the divisor with the correctly rounded float64
  division (a divisor ``2**k`` as a product by ``2**-k``: both are the correctly rounded value of the
  same real number, overflow, underflow and subnormals included), then rounded once to the output dtype (float64 or float32, round to nearest even).

Written for Truestar from the definitions in fixedpoint.py; no code from another project is used.
"""

from __future__ import annotations

from typing import Any, Dict

import torch

_K: Dict[str, Any] = {}
_TILE = 2048


def available(device: torch.device) -> bool:
    """True when the kernels can run on ``device`` (a CUDA device with Triton importable)."""
    if device.type != "cuda":
        return False
    if "ok" not in _K:
        try:
            _build()
            _K["ok"] = True
        except Exception:   # no Triton: the torch path gives the same bits
            _K["ok"] = False
    return _K["ok"]


def _build() -> None:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _gk_absmax(x_ptr, m_ptr, bad_ptr, nb, B: tl.constexpr, BP2: tl.constexpr, R: tl.constexpr,
                   F64: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
        cols = tl.arange(0, BP2)
        mask = (rows[:, None] < nb) & (cols[None, :] < B)
        ptrs = x_ptr + rows[:, None] * B + cols[None, :]
        if F64:
            bits = tl.load(ptrs.to(tl.pointer_type(tl.int64)), mask=mask, other=0)
            bits = bits & 0x7FFFFFFFFFFFFFFF
            top = tl.max(bits, axis=1)
            bad = top >= 0x7FF0000000000000
            tl.store(m_ptr.to(tl.pointer_type(tl.int64)) + rows, tl.where(bad, 0, top), mask=rows < nb)
        else:
            bits = tl.load(ptrs.to(tl.pointer_type(tl.int32)), mask=mask, other=0)
            bits = bits & 0x7FFFFFFF
            top = tl.max(bits, axis=1)
            bad = top >= 0x7F800000
            tl.store(m_ptr.to(tl.pointer_type(tl.int32)) + rows, tl.where(bad, 0, top), mask=rows < nb)
        tl.store(bad_ptr + rows, bad.to(tl.int8), mask=rows < nb)

    @triton.jit
    def _gk_encode(x_ptr, s_ptr, acc_ptr, n, B: tl.constexpr, ACC: tl.constexpr, TILE: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float64)
        s = tl.load(s_ptr + offs // B, mask=mask, other=0)
        scale = ((s + 1023) << 52).to(tl.float64, bitcast=True)
        q = libdevice.rint(x * scale).to(tl.int64)
        if ACC:
            q = q + tl.load(acc_ptr + offs, mask=mask, other=0)
        tl.store(acc_ptr + offs, q, mask=mask)

    @triton.jit
    def _gk_encode_rows(first_ptr, rows_ptr, k, stride, s_ptr, acc_ptr, n, B: tl.constexpr, FIRST: tl.constexpr,
                        ACC: tl.constexpr, TILE: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
        mask = offs < n
        s = tl.load(s_ptr + offs // B, mask=mask, other=0)
        scale = ((s + 1023) << 52).to(tl.float64, bitcast=True)
        if ACC:
            q = tl.load(acc_ptr + offs, mask=mask, other=0)
        else:
            q = tl.zeros([TILE], dtype=tl.int64)
        if FIRST:
            x = tl.load(first_ptr + offs, mask=mask, other=0).to(tl.float64)
            q += libdevice.rint(x * scale).to(tl.int64)
        for r in range(k):
            x = tl.load(rows_ptr + r * stride + offs, mask=mask, other=0).to(tl.float64)
            q += libdevice.rint(x * scale).to(tl.int64)
        tl.store(acc_ptr + offs, q, mask=mask)

    # d stays a runtime value: Triton turns an int argument equal to 1 into a constant (units = 2 gives
    # d = 1 on the power of two path), and a constant has no .to
    @triton.jit(do_not_specialize=["d"])
    def _gk_decode(t_ptr, s_ptr, o_ptr, n, d, B: tl.constexpr, DIV: tl.constexpr, F32: tl.constexpr,
                   TILE: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
        mask = offs < n
        t = tl.load(t_ptr + offs, mask=mask, other=0).to(tl.float64)
        s = tl.load(s_ptr + offs // B, mask=mask, other=0)
        scale = ((1023 - s) << 52).to(tl.float64, bitcast=True)
        x = t * scale
        if DIV == 1:
            x = libdevice.div_rn(x, d.to(tl.float64))
        if DIV == 2:   # d = 2**k: x * 2**-k is the correctly rounded x / d, as the division gives
            x = x * ((1023 - d.to(tl.int64)) << 52).to(tl.float64, bitcast=True)
        if F32:
            tl.store(o_ptr + offs, x.to(tl.float32), mask=mask)
        else:
            tl.store(o_ptr + offs, x, mask=mask)

    _K["absmax"], _K["encode"], _K["decode"] = _gk_absmax, _gk_encode, _gk_decode
    _K["rows"] = _gk_encode_rows


def block_absmax(part: torch.Tensor, block: int):
    """``(m, bad)`` of a run of whole blocks (float32 or float64, contiguous): ``m`` the largest
    ``|x|`` of each block in ``part``'s dtype (0 where ``bad``), ``bad`` a bool per block, true when the
    block holds an inf or a nan."""
    nb = part.numel() // block
    m = torch.empty(nb, dtype=part.dtype, device=part.device)
    bad = torch.empty(nb, dtype=torch.int8, device=part.device)
    if nb:
        bp2 = 1 << max(0, (block - 1).bit_length())
        r = max(1, min(64, 4096 // bp2))
        _K["absmax"][(-(-nb // r),)](part, m, bad, nb, B=block, BP2=bp2, R=r,
                                           F64=part.dtype == torch.float64, enable_fp_fusion=False)
    return m, bad.bool()


def encode_into(part: torch.Tensor, s: torch.Tensor, acc: torch.Tensor, add: bool, block: int) -> None:
    """``acc (+)= round_half_even(float64(part) * 2**s_b)`` over a run of whole blocks."""
    n = part.numel()
    if n:
        _K["encode"][(-(-n // _TILE),)](part, s, acc, n, B=block, ACC=add, TILE=_TILE, enable_fp_fusion=False)


def encode_rows(first, rows: torch.Tensor, s: torch.Tensor, acc: torch.Tensor, add: bool, block: int) -> None:
    """``acc (+)= encode(first) + sum over r of encode(rows[r])`` (int64 sums, exact in any order) over a
    run of whole blocks, in one pass: ``rows`` is ``(k, n)`` with unit stride along n, ``first`` an
    optional run of n values of the same dtype."""
    n = acc.numel()
    k = rows.shape[0]
    if n:
        f = rows if first is None else first
        _K["rows"][(-(-n // _TILE),)](f, rows, k, rows.stride(0) if k else 0, s, acc, n, B=block,
                                            FIRST=first is not None, ACC=add, TILE=_TILE, enable_fp_fusion=False)


def decode_into(total: torch.Tensor, s: torch.Tensor, out: torch.Tensor, divisor: int, block: int) -> None:
    """``out = dtype(float64(total) * 2**-s_b / divisor)`` over a run of whole blocks."""
    n = total.numel()
    if n:
        d, mode = int(divisor), 1
        if d == 1:
            mode = 0
        elif d > 0 and d & (d - 1) == 0:
            d, mode = d.bit_length() - 1, 2
        _K["decode"][(-(-n // _TILE),)](total, s, out, n, d, B=block, DIV=mode,
                                              F32=out.dtype == torch.float32, TILE=_TILE, enable_fp_fusion=False)
