"""Resampling of 2D and 3D images with fixed bits: linear and nearest, both corner conventions, written tie rules.

Docs: docs/MEDPATH.md (rules MED-RES-1 to MED-RES-8). Author: Sharven Rane, 2026-12-07. Plan 0.4 item 12.

Volumes are resampled to a common voxel spacing before a model sees them, and the model output is
resampled back. Library interpolation computes the source position of each output in floating point
(``i * scale`` with a rounded scale), so a nearest pick can land on the other neighbour for some
sizes, and the arithmetic order of a linear blend is whatever the kernel chose. Here:

* every source position is an exact fraction of integers, so the integer part, the remainder and every
  tie are decided exactly;
* a linear output is ``a + t * (b - a)`` in float32, three IEEE operations in that order, one axis at a
  time from the last, where ``t`` is the exact fraction rounded once to float32;
* a nearest output is a copy of one input value, so it has the input's bits.

Two implementations, :func:`resample` (NumPy) and :func:`resample_torch` (torch eager ops on any device),
give the same bits: each step is one correctly rounded IEEE float32 operation and nothing is fused.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .prep import PrepError

MODES = ("linear", "nearest", "nearest_asym")
TIES = ("up", "down")
# A fraction rem / den is rounded through float64 then float32. For den < 2**29 the float64 value of
# rem / den can only sit on a float32 halfway point when rem / den is that point exactly, so the two
# roundings give the correctly rounded float32 fraction (MED-RES-3).
MAX_SIZE = 1 << 27


def _check(n_in: int, n_out: int, mode: str, tie: str):
    if mode not in MODES:
        raise PrepError(f"[TS2292] resample mode must be one of {MODES}, got {mode!r}")
    if tie not in TIES:
        raise PrepError(f"[TS2292] resample tie rule must be one of {TIES}, got {tie!r}")
    if not (1 <= n_in < MAX_SIZE and 1 <= n_out < MAX_SIZE):
        raise PrepError(f"[TS2292] resample sizes must be 1 to {MAX_SIZE - 1}, got {n_in} to {n_out}")


def source_fraction(n_in: int, n_out: int, align_corners: bool) -> Tuple[np.ndarray, int]:
    """Exact source positions of the outputs along one axis, as numerators over one denominator.

    align_corners False (half pixel centers): output i samples s = (i + 1/2) n_in / n_out - 1/2,
    numerator (2 i + 1) n_in - n_out over 2 n_out. align_corners True: s = i (n_in - 1) / (n_out - 1),
    numerator i (n_in - 1) over n_out - 1, and s = 0 when n_out is 1. Numerators are not clamped here.

    Args:
        n_in: input size.
        n_out: output size.
        align_corners: the corner convention.
    Returns:
        (int64 numerators [n_out], denominator).
    """
    i = np.arange(n_out, dtype=np.int64)
    if align_corners:
        if n_out == 1:
            return np.zeros(1, np.int64), 1
        return i * (n_in - 1), n_out - 1
    return (2 * i + 1) * n_in - n_out, 2 * n_out


def axis_plan(n_in: int, n_out: int, mode: str = "linear", align_corners: bool = False, tie: str = "up"):
    """Source indices (and linear fractions) of one axis, decided in exact integer arithmetic.

    Args:
        n_in: input size.
        n_out: output size.
        mode: "linear", "nearest" (rounds the position of :func:`source_fraction`) or "nearest_asym"
            (floor(i n_in / n_out), no tie possible, no align_corners variant).
        align_corners: corner convention (see :func:`source_fraction`).
        tie: for "nearest", the pick when the position is exactly halfway between two inputs: "up" the
            higher index, "down" the lower one.
    Returns:
        linear: (i0, i1, t) with int64 indices and float32 fractions; nearest: (idx,) int64.
    Raises:
        TS2292: an unknown mode or tie rule, or a size outside 1 to 2**27 - 1.
    """
    _check(n_in, n_out, mode, tie)
    if mode == "nearest_asym":
        if align_corners:
            raise PrepError("[TS2292] nearest_asym has no align_corners variant")
        return (np.arange(n_out, dtype=np.int64) * n_in // n_out,)
    num, den = source_fraction(n_in, n_out, align_corners)
    num = np.clip(num, 0, (n_in - 1) * den)            # MED-RES-2: positions clamp to [0, n_in - 1]
    i0 = num // den
    rem = num - i0 * den
    if mode == "nearest":
        twice = 2 * rem
        up = (twice > den) | ((twice == den) & (tie == "up"))
        return (np.minimum(i0 + up.astype(np.int64), n_in - 1),)
    i1 = np.minimum(i0 + 1, n_in - 1)
    t = (rem.astype(np.float64) / np.float64(den)).astype(np.float32)
    return i0, i1, t


def _targets(ndim: int, shape: Sequence[int]):
    k = len(shape)
    if k < 1 or k > ndim:
        raise PrepError(f"[TS2292] resample target {tuple(shape)} does not fit an array of rank {ndim}")
    return k


def resample(x: np.ndarray, shape: Sequence[int], mode: str = "linear", align_corners: bool = False,
             tie: str = "up") -> np.ndarray:
    """Resample the last len(shape) axes of a float32 array (NumPy).

    Axes are done one at a time from the last. Linear: each output is ``a + t * (b - a)`` in float32
    (MED-RES-4). Nearest: a copy of the picked input value (MED-RES-5). An axis already at its target
    size is left as it is.

    Args:
        x: float32 array (nearest also takes integer arrays, for label maps).
        shape: target sizes of the last axes.
        mode: "linear" (bilinear in 2D, trilinear in 3D), "nearest" or "nearest_asym".
        align_corners: corner convention.
        tie: nearest tie rule, "up" or "down".
    Returns:
        array of x's dtype (float32 for linear).
    Raises:
        TS2292: a bad mode, tie rule or size.
    """
    y = np.asarray(x)
    if mode == "linear":
        y = y.astype(np.float32, copy=False)
    k = _targets(y.ndim, shape)
    for j in range(k - 1, -1, -1):
        ax = y.ndim - k + j
        n_in, n_out = y.shape[ax], int(shape[j])
        plan = axis_plan(n_in, n_out, mode, align_corners, tie)
        if n_in == n_out:
            continue
        if mode != "linear":
            y = np.take(y, plan[0], axis=ax)
            continue
        i0, i1, t = plan
        a = np.take(y, i0, axis=ax)
        b = np.take(y, i1, axis=ax)
        sh = [1] * y.ndim
        sh[ax] = n_out
        t = t.reshape(sh)
        d = np.subtract(b, a, dtype=np.float32)
        y = np.add(a, np.multiply(t, d, dtype=np.float32), dtype=np.float32)
    return y


def resample_torch(x, shape: Sequence[int], mode: str = "linear", align_corners: bool = False, tie: str = "up"):
    """The same resampling with torch eager ops on x's device (CPU or CUDA); bits equal :func:`resample`.

    Each linear step is three separate eager kernels (sub, mul, add), each a correctly rounded IEEE
    float32 operation, so no multiply and add is fused into one rounding.

    Args:
        x: torch tensor, float32 for linear.
        shape: target sizes of the last axes.
        mode: "linear", "nearest" or "nearest_asym".
        align_corners: corner convention.
        tie: nearest tie rule.
    Returns:
        torch tensor on x's device.
    Raises:
        TS2292: a bad mode, tie rule or size, or a linear input that is not float32.
    """
    import torch

    if mode == "linear" and x.dtype != torch.float32:
        raise PrepError(f"[TS2292] linear resampling takes float32, got {x.dtype}")
    y = x
    k = _targets(y.dim(), shape)
    for j in range(k - 1, -1, -1):
        ax = y.dim() - k + j
        n_in, n_out = int(y.shape[ax]), int(shape[j])
        plan = axis_plan(n_in, n_out, mode, align_corners, tie)
        if n_in == n_out:
            continue
        if mode != "linear":
            y = torch.index_select(y, ax, torch.from_numpy(plan[0]).to(y.device))
            continue
        i0, i1, t = plan
        a = torch.index_select(y, ax, torch.from_numpy(i0).to(y.device))
        b = torch.index_select(y, ax, torch.from_numpy(i1).to(y.device))
        sh = [1] * y.dim()
        sh[ax] = n_out
        tt = torch.from_numpy(t).to(y.device).reshape(sh)
        d = torch.sub(b, a)
        y = torch.add(a, torch.mul(tt, d))
    return y.contiguous()


def zoom_shape(shape: Sequence[int], spacing: Sequence, target: Sequence) -> Tuple[int, ...]:
    """Output shape that brings voxel spacing ``spacing`` to ``target``: round_half_even(n s / t), at least 1.

    The sizes are computed from exact fractions (spacings are taken as given decimals, e.g. "0.7" or
    0.7 both mean 7/10), so the shape never depends on float rounding (MED-RES-8).

    Args:
        shape: input sizes.
        spacing: input spacing per axis (str, int, float or Fraction).
        target: target spacing per axis.
    Returns:
        tuple of output sizes.
    """
    from fractions import Fraction

    def frac(v):
        return Fraction(str(v)) if isinstance(v, float) else Fraction(v)

    out = []
    for n, s, t in zip(shape, spacing, target):
        q = Fraction(int(n)) * frac(s) / frac(t)
        out.append(max(1, round(q)))           # Python round of a Fraction is half to even
    return tuple(out)
