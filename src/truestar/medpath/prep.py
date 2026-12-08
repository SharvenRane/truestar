"""Preprocessing with one fixed formula per step, so its bits do not depend on threads or machines.

Docs: docs/MEDPATH.md. Author: Sharven Rane, 2026-12-06.

Every step is either elementwise IEEE arithmetic in a written order (NumPy evaluates one ufunc at a
time, so no multiply and add is ever contracted into a fused one) or a sum taken with the order free
sum (docs/ORDER_FREE_SUM.md), whose bits do not depend on the order of its terms. No library
interpolation or reduction whose internal order may change with the thread count or SIMD width is
used.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from ..codes import CodedError
from ..kernel.ordersum import MAX_TERMS, order_free_sum_numpy


class PrepError(CodedError, ValueError):
    """TS2292: a preprocessing or tiling setting is out of range (a window width of 0 or less, a
    target size of 0, a patch or step that does not fit, too many voxels for one order free sum).

    Args:
        The arguments are those of ValueError: the message, naming the setting that does not fit.
    """

    code = "TS2292"


def window(x: np.ndarray, center: float, width: float) -> np.ndarray:
    """Clip to [center - width / 2, center + width / 2] and map that range to [0, 1], in float32.

    Computed as ``(clip(x, lo, hi) - lo) / (hi - lo)``, each step one IEEE float32 operation.

    Args:
        x: float32 array (modality values, e.g. Hounsfield units).
        center: window center.
        width: window width, above 0.
    Returns:
        float32 array of the same shape.
    Raises:
        TS2292: width not above 0.
    """
    if not width > 0:
        raise PrepError(f"[TS2292] window width must be above 0, got {width}")
    lo = np.float32(center - width / 2.0)
    hi = np.float32(center + width / 2.0)
    x = np.asarray(x, np.float32)
    y = np.minimum(np.maximum(x, lo), hi)
    return ((y - lo) / (hi - lo)).astype(np.float32)


def _axis_weights(n_in: int, n_out: int):
    """Source index pairs and float32 fractions of half pixel centered linear interpolation.

    Output i samples at s = (i + 1/2) n_in / n_out - 1/2, written as the exact fraction
    num / den with num = (2 i + 1) n_in - n_out and den = 2 n_out; s is clamped to [0, n_in - 1].
    The integer part and remainder are integers; the fraction remainder / den is one float64
    division rounded once to float32."""
    i = np.arange(n_out, dtype=np.int64)
    num = (2 * i + 1) * n_in - n_out
    den = 2 * n_out
    num = np.clip(num, 0, (n_in - 1) * den)
    i0 = num // den
    rem = num - i0 * den
    i1 = np.minimum(i0 + 1, n_in - 1)
    t = (rem.astype(np.float64) / np.float64(den)).astype(np.float32)
    return i0, i1, t


def resize(x: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Linear resize of the last len(shape) axes, one axis at a time from the last, half pixel centered.

    Matches torch.nn.functional.interpolate(mode="bilinear" or "trilinear", align_corners=False)
    to float32 rounding (it is not that function: its bits are fixed here). Each output is
    ``a + t * (b - a)`` in float32, three operations in that order.

    Args:
        x: float32 array.
        shape: target sizes of the last axes, each 1 or more.
    Returns:
        float32 array.
    Raises:
        TS2292: a target size below 1.
    """
    y = np.asarray(x, np.float32)
    k = len(shape)
    for j in range(k - 1, -1, -1):
        ax = y.ndim - k + j
        n_out = int(shape[j])
        if n_out < 1:
            raise PrepError(f"[TS2292] resize target sizes must be 1 or more, got {tuple(shape)}")
        if y.shape[ax] == n_out:
            continue
        i0, i1, t = _axis_weights(y.shape[ax], n_out)
        a = np.take(y, i0, axis=ax)
        b = np.take(y, i1, axis=ax)
        sh = [1] * y.ndim
        sh[ax] = n_out
        t = t.reshape(sh)
        y = (a + t * (b - a)).astype(np.float32)
    return y


def osum_all(x: np.ndarray) -> np.float32:
    """Order free float32 sum of every element (docs/ORDER_FREE_SUM.md).

    Args:
        x: float32 array, at most 2**24 - 1 elements.
    Returns:
        a float32 scalar.
    Raises:
        TS2292: more elements than one order free sum takes.
    """
    f = np.asarray(x, np.float32).reshape(-1)
    if f.size > MAX_TERMS:
        raise PrepError(f"[TS2292] {f.size} values in one order free sum; at most {MAX_TERMS}")
    return np.float32(order_free_sum_numpy(f, axis=0))


def zscore(x: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """(x - mean) / std with mean and variance from order free sums, so the bits do not depend on order.

    mean = osum(x) / n, var = osum((x - mean)**2) / n, std = sqrt(var) (all float32, each one IEEE
    operation; sqrt is correctly rounded). A constant image gets std 1.

    Args:
        x: float32 array.
    Returns:
        (normalized float32 array, mean, std).
    """
    x = np.asarray(x, np.float32)
    n = np.float32(x.size)
    mean = np.float32(osum_all(x) / n)
    d = (x - mean).astype(np.float32)
    var = np.float32(osum_all(d * d) / n)
    std = np.float32(np.sqrt(var)) if var > 0 else np.float32(1.0)
    return (d / std).astype(np.float32), float(mean), float(std)
