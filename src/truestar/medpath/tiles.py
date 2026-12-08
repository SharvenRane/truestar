"""Overlapping patch inference with an order free aggregation (docs/MEDPATH.md).

Author: Sharven Rane, 2026-12-06. Plan 0.4 item 12.

Sliding window inference cuts an image into overlapping patches, runs the model on each and adds
the weighted patch outputs where they overlap. The usual accumulator adds patches in the order they
finish, often in float16, so the result changes with the patch batch size, the worker count and the
device. Here each patch writes its weighted output into its own slot, and the slots are added per
voxel with the order free sum (docs/ORDER_FREE_SUM.md): the bits do not depend on which patch
finished first, how patches were batched or how many threads ran them.

Slots: along an axis, patch j covers [s_j, s_j + P). Any voxel is covered by at most m consecutive
patches (m computed from the starts), so j mod m differs between every two patches that share a
voxel, and the slot of a patch is its tuple (j_d mod m_d). The slot buffer holds prod(m_d) copies
of the output: the price of order freedom is memory, not time.

Weights are integers, so the weight sums are exact: a separable tent, w(i) = min(i + 1, P - i)
(products exact in float32 for patches up to 4096 voxels per axis in 2D), a constant 1, or an
integer Gaussian (:func:`gauss`, 2026-12-07): exp(-(i - c)^2 / (2 sigma^2)) scaled to 2**bits and
rounded once from a 60 digit decimal evaluation, so its integers are the same on every machine, with
bits = 24 // ndim so the product over the axes is at most 2**24 and exact in float32 (MED-AGG-1).
The result of a voxel is round32(round64(S / W)) with S the order free sum of its slots and W the
exact integer weight sum (MED-AGG-3).
"""

from __future__ import annotations

import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..kernel.ordersum import MAX_TERMS, order_free_sum_numpy
from .prep import PrepError


def starts(size: int, patch: int, step: int) -> List[int]:
    """Patch start positions along one axis: 0, step, 2 step, ... and a last one at size - patch.

    Args:
        size: axis length, at least patch.
        patch: patch length.
        step: distance between starts, 1 to patch.
    Returns:
        sorted distinct start positions covering the axis.
    Raises:
        TS2292: patch above size, or step outside [1, patch].
    """
    if patch > size or patch < 1:
        raise PrepError(f"[TS2292] patch {patch} does not fit the axis of {size} (pad the image first)")
    if not 1 <= step <= patch:
        raise PrepError(f"[TS2292] step {step} must be 1 to patch {patch}")
    s = list(range(0, size - patch + 1, step))
    if s[-1] != size - patch:
        s.append(size - patch)
    return s


def _cover(size, patch, st):
    c = np.zeros(size, np.int64)
    for s in st:
        c[s:s + patch] += 1
    return int(c.max())


BLENDS = ("tent", "constant", "gauss")


def gauss(patch: int, sigma: Tuple[int, int] = (1, 8), bits: int = 8) -> np.ndarray:
    """Integer Gaussian weights of one axis, int64, the same on every machine.

    w(i) = max(1, round_half_even(2**bits * exp(-(i - c)**2 / (2 s**2)))) with c = (patch - 1) / 2 and
    s = patch * sigma[0] / sigma[1]. The exponent is the exact fraction
    -(2 i - patch + 1)**2 sigma[1]**2 / (8 patch**2 sigma[0]**2); it is divided, exponentiated and
    scaled in Python's decimal arithmetic at 60 significant digits (each step correctly rounded, half
    to even), then rounded half to even to an integer. No float exp is involved, so the weights do not
    depend on the C library (MED-AGG-1).

    Args:
        patch: the patch length along one axis.
        sigma: the standard deviation as a fraction (numerator, denominator) of the patch length
            (default 1/8).
        bits: the center weight is 2**bits (default 8: three axes multiply to at most 2**24).
    Returns:
        int64 array [patch], symmetric, every entry 1 to 2**bits.
    Raises:
        TS2292: a patch below 1, a sigma that is not positive, or bits outside 1 to 24.
    """
    from decimal import ROUND_HALF_EVEN, Decimal, localcontext

    num, den = int(sigma[0]), int(sigma[1])
    if patch < 1 or num < 1 or den < 1 or not 1 <= bits <= 24:
        raise PrepError(f"[TS2292] gauss needs patch >= 1, a positive sigma and bits 1 to 24, got {patch}, "
                        f"{sigma}, {bits}")
    out = np.empty(patch, np.int64)
    with localcontext() as ctx:
        ctx.prec = 60
        ctx.rounding = ROUND_HALF_EVEN
        b = Decimal(8 * patch * patch * num * num)
        scale = Decimal(1 << bits)
        for i in range(patch):
            a = Decimal((2 * i - patch + 1) ** 2 * den * den)
            v = ((-a / b).exp() * scale).to_integral_value(rounding=ROUND_HALF_EVEN)
            out[i] = max(1, int(v))
    return out


def tent(patch: int) -> np.ndarray:
    """Integer tent weights min(i + 1, patch - i), int64.

    Args:
        patch: the patch length along one axis.
    """
    i = np.arange(patch, dtype=np.int64)
    return np.minimum(i + 1, patch - i)


@dataclasses.dataclass(frozen=True)
class PatchPlan:
    """The patches of an image: start tuples, slot tuples and the integer weight map.

    Args:
        shape: spatial shape of the image.
        patch: spatial shape of a patch.
        step: step per axis.
        starts: per axis start lists.
        slots_per_axis: m per axis (the most patches covering one voxel along it).
        weighted: True for tent weights, False for constant 1 (kept for older callers; ``blend`` wins).
        blend: "tent", "constant" or "gauss" (default: "tent" when weighted, else "constant").
        sigma: Gaussian standard deviation as a fraction of the patch length (numerator, denominator).
    """

    shape: Tuple[int, ...]
    patch: Tuple[int, ...]
    step: Tuple[int, ...]
    starts: Tuple[Tuple[int, ...], ...]
    slots_per_axis: Tuple[int, ...]
    weighted: bool = True
    blend: Optional[str] = None
    sigma: Tuple[int, int] = (1, 8)

    def __post_init__(self):
        b = self.blend if self.blend is not None else ("tent" if self.weighted else "constant")
        if b not in BLENDS:
            raise PrepError(f"[TS2292] blend must be one of {BLENDS}, got {b!r}")
        object.__setattr__(self, "blend", b)
        object.__setattr__(self, "weighted", b != "constant")

    @staticmethod
    def make(shape: Sequence[int], patch: Sequence[int], overlap: float = 0.5, weighted: bool = True,
             blend: Optional[str] = None, sigma: Tuple[int, int] = (1, 8)) -> "PatchPlan":
        """Plan patches with the given overlap fraction (0 <= overlap < 1), step = patch - floor(patch * overlap).

        Args:
            shape: spatial image shape.
            patch: spatial patch shape (same length).
            overlap: fraction of a patch shared with its neighbour.
            weighted: tent weights (True) or constant weights; ignored when ``blend`` is given.
            blend: "tent", "constant" or "gauss".
            sigma: Gaussian standard deviation as a fraction of the patch length.
        Returns:
            a PatchPlan.
        Raises:
            TS2292: a patch larger than the image, or overlap outside [0, 1).
        """
        if not 0.0 <= overlap < 1.0:
            raise PrepError(f"[TS2292] overlap must be in [0, 1), got {overlap}")
        if len(shape) != len(patch):
            raise PrepError(f"[TS2292] patch {tuple(patch)} and image {tuple(shape)} differ in rank")
        step = tuple(max(1, p - int(np.floor(p * overlap))) for p in patch)
        st = tuple(tuple(starts(n, p, s)) for n, p, s in zip(shape, patch, step))
        m = tuple(_cover(n, p, s) for n, p, s in zip(shape, patch, st))
        return PatchPlan(tuple(shape), tuple(patch), step, st, m, weighted, blend, tuple(sigma))

    def patches(self) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
        """Every patch as (grid index tuple, start tuple), in row major grid order."""
        out = []
        for idx in np.ndindex(*[len(s) for s in self.starts]):
            out.append((tuple(int(i) for i in idx), tuple(self.starts[d][i] for d, i in enumerate(idx))))
        return out

    def axis_weights(self, d: int) -> np.ndarray:
        """Integer weights along axis d, int64.

        Args:
            d: the axis.
        """
        p = self.patch[d]
        if self.blend == "tent":
            return tent(p)
        if self.blend == "gauss":
            return gauss(p, self.sigma, 24 // len(self.patch))
        return np.ones(p, np.int64)

    def weight(self) -> np.ndarray:
        """The patch weight map, int64, product of the per axis weights."""
        w = np.ones((), np.int64)
        for d in range(len(self.patch)):
            w = np.multiply.outer(w, self.axis_weights(d))
        return w

    def slot(self, idx: Sequence[int]) -> int:
        """Flat slot number of the patch with grid index idx.

        Args:
            idx: the patch's grid index, one entry per axis.
        """
        s = 0
        for i, m in zip(idx, self.slots_per_axis):
            s = s * m + (i % m)
        return s

    @property
    def n_slots(self) -> int:
        """Number of slots, prod of slots_per_axis."""
        return int(np.prod(self.slots_per_axis))


class SlotAccumulator:
    """Collect weighted patch outputs in per patch slots, then add them per voxel in an order free way.

    Args:
        plan: the :class:`PatchPlan`.
        channels: output channels of the model.
    """

    def __init__(self, plan: PatchPlan, channels: int):
        if plan.n_slots > MAX_TERMS:
            raise PrepError(f"[TS2292] {plan.n_slots} slots per voxel; at most {MAX_TERMS}")
        self.plan = plan
        self.channels = channels
        self.buf = np.zeros((channels,) + plan.shape + (plan.n_slots,), np.float32)
        self.wsum = np.zeros(plan.shape, np.int64)
        self.w = plan.weight()
        self.wf = self.w.astype(np.float32)
        if not np.array_equal(self.wf.astype(np.int64), self.w):
            raise PrepError("[TS2292] patch weights do not fit float32 exactly; use smaller patches")
        self._seen = set()
        self._lock = threading.Lock()

    def add(self, idx: Sequence[int], start: Sequence[int], out: np.ndarray):
        """Store one patch output (channels first, patch shaped), weighted, in its slot.

        Args:
            idx: grid index of the patch.
            start: start tuple.
            out: float32 array [channels, *patch].
        """
        idx = tuple(idx)
        sl = tuple(slice(s, s + p) for s, p in zip(start, self.plan.patch))
        contrib = (np.asarray(out, np.float32) * self.wf).astype(np.float32)
        k = self.plan.slot(idx)
        with self._lock:
            if idx in self._seen:
                raise PrepError(f"[TS2292] patch {idx} added twice")
            self._seen.add(idx)
            self.buf[(slice(None),) + sl + (k,)] = contrib
            self.wsum[sl] += self.w

    def result(self) -> np.ndarray:
        """Per voxel order free sum of the slots divided by the exact weight sum, float32 [channels, *shape]."""
        if len(self._seen) != len(self.plan.patches()):
            raise PrepError(f"[TS2292] {len(self._seen)} of {len(self.plan.patches())} patches were added")
        total = order_free_sum_numpy(self.buf, axis=-1)
        return divide_by_weight(total, self.wsum)


class TorchSlotAccumulator:
    """:class:`SlotAccumulator` on a torch device (CPU or CUDA), with the same bits (MED-AGG-4).

    The weighted output is one float32 multiply, the slots are added with
    ``ordersum.order_free_sum`` (torch integer ops, the same definition as the NumPy one), and the
    division is round32(round64(S / W)) as in :func:`divide_by_weight`.

    Args:
        plan: the :class:`PatchPlan`.
        channels: output channels of the model.
        device: a torch device ("cpu", "cuda", ...).
    """

    def __init__(self, plan: PatchPlan, channels: int, device="cpu"):
        import torch

        if plan.n_slots > MAX_TERMS:
            raise PrepError(f"[TS2292] {plan.n_slots} slots per voxel; at most {MAX_TERMS}")
        self.plan, self.channels, self.device = plan, channels, torch.device(device)
        self.buf = torch.zeros((channels,) + plan.shape + (plan.n_slots,), dtype=torch.float32, device=self.device)
        self.wsum = torch.zeros(plan.shape, dtype=torch.int64, device=self.device)
        w = plan.weight()
        wf = w.astype(np.float32)
        if not np.array_equal(wf.astype(np.int64), w):
            raise PrepError("[TS2292] patch weights do not fit float32 exactly; use smaller patches")
        self.w = torch.from_numpy(w).to(self.device)
        self.wf = torch.from_numpy(wf).to(self.device)
        self._seen = set()
        self._lock = threading.Lock()

    def add(self, idx: Sequence[int], start: Sequence[int], out):
        """Store one patch output (channels first, patch shaped), weighted, in its slot.

        Args:
            idx: grid index of the patch.
            start: start tuple.
            out: float32 [channels, *patch], a torch tensor or a NumPy array.
        """
        import torch

        idx = tuple(idx)
        o = out if isinstance(out, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(out, np.float32))
        if o.dtype != torch.float32:
            raise PrepError(f"[TS2292] patch outputs must be float32, got {o.dtype}")
        contrib = torch.mul(o.to(self.device), self.wf)
        sl = tuple(slice(s, s + p) for s, p in zip(start, self.plan.patch))
        k = self.plan.slot(idx)
        with self._lock:
            if idx in self._seen:
                raise PrepError(f"[TS2292] patch {idx} added twice")
            self._seen.add(idx)
            self.buf[(slice(None),) + sl + (k,)] = contrib
            self.wsum[sl] += self.w

    def result(self):
        """Order free slot sums divided by the exact weight sums, float32 torch tensor [channels, *shape]."""
        import torch

        from ..kernel.ordersum import order_free_sum

        if len(self._seen) != len(self.plan.patches()):
            raise PrepError(f"[TS2292] {len(self._seen)} of {len(self.plan.patches())} patches were added")
        total = order_free_sum(self.buf, dim=-1)
        return torch.div(total.to(torch.float64), self.wsum.to(torch.float64)).to(torch.float32)


def divide_by_weight(total: np.ndarray, wsum: np.ndarray) -> np.ndarray:
    """round32(round64(total / wsum)) for float32 totals and exact int64 weight sums (MED-AGG-3).

    Both roundings are IEEE operations, so the bits are fixed on every machine. When wsum is below
    2**24 (every tent plan) the result equals the single float32 division total / float32(wsum).

    Args:
        total: float32 array of order free slot sums.
        wsum: int64 array of weight sums (below 2**53).
    """
    return (np.asarray(total, np.float32).astype(np.float64) / np.asarray(wsum, np.int64).astype(np.float64)) \
        .astype(np.float32)


def running_sum(plan: PatchPlan, outs, channels: int, dtype=np.float16) -> np.ndarray:
    """The usual accumulator, for comparison: add weighted patch outputs in the given order in ``dtype``.

    Args:
        plan: the PatchPlan.
        outs: (grid index, start, output) triples in the order they finished.
        channels: output channels.
        dtype: accumulator dtype (float16, as some reference inference code uses, or float32).
    Returns:
        float32 array [channels, *shape]; its bits depend on the order of ``outs``.
    """
    acc = np.zeros((channels,) + plan.shape, dtype)
    ws = np.zeros(plan.shape, dtype)
    w = plan.weight().astype(dtype)
    for idx, st, o in outs:
        sl = (slice(None),) + tuple(slice(s, s + p) for s, p in zip(st, plan.patch))
        acc[sl] = (acc[sl] + (np.asarray(o, dtype) * w)).astype(dtype)
        ws[sl[1:]] = (ws[sl[1:]] + w).astype(dtype)
    return (acc.astype(np.float32) / ws.astype(np.float32)).astype(np.float32)


def infer(image: np.ndarray, predict: Callable[[np.ndarray], np.ndarray], plan: PatchPlan, channels: int, *,
          batch: int = 1, workers: int = 1, order: Optional[Sequence[int]] = None, serialize_model: bool = True,
          on_patch: Optional[Callable] = None, device=None):
    """Sliding window inference with the order free aggregation.

    Args:
        image: float32 [in_channels, *shape].
        predict: model callable, float32 [B, in_channels, *patch] to float32 [B, channels, *patch];
            its rows must not depend on the batch (a Truestar compiled program is batch invariant).
        plan: the PatchPlan for image's spatial shape.
        channels: output channels.
        batch: patches per model call.
        workers: threads that cut patches, call the model and store slots.
        order: a permutation of the patch list to process in (default the grid order); for tests and
            for showing order freedom.
        serialize_model: hold a lock around each model call (default True; a compiled CPU program
            may share a parallel runtime that does not take concurrent callers).
        on_patch: called with (grid index, start, output) for each patch as it is stored.
        device: None (default) aggregates in NumPy and returns a NumPy array; a torch device
            aggregates there with :class:`TorchSlotAccumulator` (same bits) and returns a torch tensor.
            The model may then return torch tensors on that device.
    Returns:
        float32 [channels, *shape].
    """
    pl = plan.patches()
    if order is not None:
        if sorted(order) != list(range(len(pl))):
            raise PrepError("[TS2292] order must be a permutation of the patch indices")
        pl = [pl[i] for i in order]
    acc = SlotAccumulator(plan, channels) if device is None else TorchSlotAccumulator(plan, channels, device)
    groups = [pl[i:i + batch] for i in range(0, len(pl), max(1, batch))]
    mlock = threading.Lock()

    def run(group):
        x = np.stack([image[(slice(None),) + tuple(slice(s, s + p) for s, p in zip(st, plan.patch))]
                      for _, st in group]).astype(np.float32)
        if serialize_model:
            with mlock:
                y = predict(x)
        else:
            y = predict(x)
        if device is None:
            y = np.asarray(y, np.float32)
        for (idx, st), o in zip(group, y):
            acc.add(idx, st, o)
            if on_patch is not None:
                on_patch(idx, st, o)

    if workers <= 1:
        for g in groups:
            run(g)
    else:
        with ThreadPoolExecutor(workers) as ex:
            for f in [ex.submit(run, g) for g in groups]:
                f.result()
    return acc.result()
