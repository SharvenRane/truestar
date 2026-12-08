"""Postprocessing with written tie rules: class labels, connected regions and box suppression.

Docs: docs/MEDPATH.md. Author: Sharven Rane, 2026-12-06.

Every decision here is made on exact comparisons with a stated tie rule, so equal inputs give equal
outputs in a fixed order no matter how the input rows were ordered or how many threads produced them:

* label: the class with the largest score, the lowest class index on a tie (as SEM-ARGMAX-2 of
  docs/SEMANTICS.md); a non finite score is refused (TS2293) rather than given a meaning.
* regions: connected foreground voxels (faces only, 4 neighbours in 2D, 6 in 3D), numbered 1, 2, ...
  in row major order of each region's first voxel.
* suppression: boxes sorted by score descending, then by the box coordinates ascending, then by the
  input position (only for exact duplicates, whose output is the same either way); overlap compared
  in exact integer arithmetic (intersection * den > num * union for an IoU threshold num / den).
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction
from typing import List, Sequence, Tuple

import numpy as np

from ..codes import CodedError
from .prep import osum_all


class NonFiniteScoreError(CodedError, ValueError):
    """TS2293: a model score fed to a decision (label, region score, box) is NaN or infinite.

    Args:
        The arguments are those of ValueError: the message, naming where the score is not finite.
    """

    code = "TS2293"


def label(scores: np.ndarray) -> np.ndarray:
    """Per voxel class: argmax over axis 0, the lowest class index on a tie.

    Args:
        scores: float array [classes, *shape], every value finite.
    Returns:
        int32 array [*shape].
    Raises:
        TS2293: a NaN or infinite score.
    """
    s = np.asarray(scores)
    if not np.isfinite(s).all():
        bad = np.argwhere(~np.isfinite(s))[0]
        raise NonFiniteScoreError(f"[TS2293] score at {tuple(int(i) for i in bad)} is {s[tuple(bad)]}; a label needs finite "
                                  "scores")
    best = np.zeros(s.shape[1:], np.int32)
    top = s[0].copy()
    for c in range(1, s.shape[0]):
        better = s[c] > top          # strictly greater: an equal later class never wins
        best[better] = c
        top = np.where(better, s[c], top)
    return best


def regions(mask: np.ndarray) -> np.ndarray:
    """Face connected regions of a boolean mask, numbered in row major order of their first voxel.

    Minimum label propagation: every foreground voxel starts with its own row major index, and takes
    the minimum over its face neighbours until nothing changes; a region ends labelled by its first
    voxel's index, and the labels are then renumbered 1, 2, ... in increasing order.

    Args:
        mask: bool array, 2D or 3D.
    Returns:
        int32 array, 0 for background.
    """
    m = np.asarray(mask, bool)
    big = np.iinfo(np.int64).max
    lab = np.where(m, np.arange(m.size, dtype=np.int64).reshape(m.shape), big)
    while True:
        new = lab.copy()
        for ax in range(m.ndim):
            for sh in (1, -1):
                nb = np.full_like(lab, big)
                src = [slice(None)] * m.ndim
                dst = [slice(None)] * m.ndim
                if sh == 1:
                    src[ax], dst[ax] = slice(0, -1), slice(1, None)
                else:
                    src[ax], dst[ax] = slice(1, None), slice(0, -1)
                nb[tuple(dst)] = lab[tuple(src)]
                new = np.minimum(new, nb)
        new = np.where(m, new, big)
        if np.array_equal(new, lab):
            break
        lab = new
    out = np.zeros(m.shape, np.int32)
    roots = np.unique(lab[m])
    out[m] = (np.searchsorted(roots, lab[m]) + 1).astype(np.int32)
    return out


@dataclasses.dataclass(frozen=True)
class Box:
    """A detection: integer box (lo inclusive, hi exclusive per axis), its class and score.

    Args:
        lo: lower corner per axis.
        hi: upper corner per axis (exclusive).
        cls: class index.
        score: float32 score as a Python float.
        voxels: voxels in the region.
    """

    lo: Tuple[int, ...]
    hi: Tuple[int, ...]
    cls: int
    score: float
    voxels: int


def boxes(labels: np.ndarray, probs: np.ndarray, background: int = 0) -> List[Box]:
    """One box per face connected region of each non background class, scored by the region's mean probability.

    The mean is an order free sum of the region's float32 probabilities divided by the voxel count.

    Args:
        labels: int array [*shape] from :func:`label`.
        probs: float32 [classes, *shape] (softmax or another per class score).
        background: the class with no boxes.
    Returns:
        boxes in class order, then region order.
    Raises:
        TS2293: a non finite probability inside a region.
    """
    out = []
    for c in range(probs.shape[0]):
        if c == background:
            continue
        reg = regions(labels == c)
        for r in range(1, int(reg.max()) + 1):
            where = np.nonzero(reg == r)
            vals = probs[c][where].astype(np.float32)
            if not np.isfinite(vals).all():
                raise NonFiniteScoreError(f"[TS2293] non finite probability in class {c} region {r}")
            mean = np.float32(osum_all(vals) / np.float32(vals.size))
            out.append(Box(tuple(int(w.min()) for w in where), tuple(int(w.max()) + 1 for w in where), c,
                           float(mean), int(vals.size)))
    return out


def _area(lo, hi):
    a = 1
    for l, h in zip(lo, hi):
        a *= max(0, h - l)
    return a


def suppress(dets: Sequence[Box], iou: float = 0.5, per_class: bool = True) -> List[Box]:
    """Greedy box suppression with a total order and exact overlap tests.

    Order: score descending, then cls, lo, hi and voxels ascending, then input position (only exact
    duplicates reach it, so the output does not depend on it). A box is dropped when
    its IoU with a kept box (same class when per_class) is above ``iou``, tested as
    intersection * den > num * union with iou = num / den exactly (the float's own value).

    Args:
        dets: boxes.
        iou: overlap threshold in [0, 1].
        per_class: compare only boxes of one class.
    Returns:
        the kept boxes in the order above; the same list for every permutation of ``dets``.
    Raises:
        TS2293: a non finite score.
    """
    for b in dets:
        if not np.isfinite(b.score):
            raise NonFiniteScoreError(f"[TS2293] box {b} has a non finite score")
    fr = Fraction(iou)
    num, den = fr.numerator, fr.denominator
    order = sorted(range(len(dets)), key=lambda i: (-dets[i].score, dets[i].cls, dets[i].lo, dets[i].hi, dets[i].voxels, i))
    kept: List[Box] = []
    for i in order:
        b = dets[i]
        drop = False
        for k in kept:
            if per_class and k.cls != b.cls:
                continue
            ilo = tuple(max(x, y) for x, y in zip(b.lo, k.lo))
            ihi = tuple(min(x, y) for x, y in zip(b.hi, k.hi))
            inter = _area(ilo, ihi)
            union = _area(b.lo, b.hi) + _area(k.lo, k.hi) - inter
            if inter * den > num * union:
                drop = True
                break
        if not drop:
            kept.append(b)
    return kept
