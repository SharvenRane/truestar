"""A 3D segmentation path with fixed bits: resample to a spacing, sliding window with Gaussian blending, resample back.

Docs: docs/MEDPATH.md. Author: Sharven Rane, 2026-12-07. Plan 0.4 item 12.

Engineering only: the default model is an untrained :class:`~truestar.medpath.unet3d.UNet3d` and the
default volume is synthetic (:func:`synthetic_volume`); nothing here makes a clinical claim.

Stages, each with its own sha256 in :attr:`VolumeResult.digests`:

* ``input``: the stored integer voxels.
* ``resampled``: modality values (float32 of the integers, exact), optional window, linear
  resampling to the target spacing (:func:`~truestar.medpath.resample.resample`).
* ``preprocess``: z score with order free sums, zero padding up to the patch.
* ``model``: sliding window inference, Gaussian blended slot aggregation (order free).
* ``back``: probabilities cropped and resampled linearly to the input grid.
* ``labels``: argmax with the lowest class index on a tie.

``ops_device`` moves the resampling and the aggregation to a torch device (e.g. "cuda"); those two
stages give the same bits there as in NumPy (MED-RES-6, MED-AGG-4). The model stage runs on the
model's own executor; its bits across devices are those of Truestar's compiled programs
(docs/BITS_SCOPE.md), not a promise of this page.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .pipeline import _sha
from .post import label
from .prep import PrepError, window, zscore
from .resample import resample, resample_torch, zoom_shape
from .tiles import PatchPlan, infer

STAGES = ("input", "resampled", "preprocess", "model", "back", "labels")


def _mix(z: np.ndarray) -> np.ndarray:
    """A 64 bit integer mixer (multiply, xor and shift on uint64; the same bits on every machine)."""
    z = z.astype(np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(31))) * np.uint64(0x7FB5D329728EA185)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x81DADEF4BC2DD44D)
        z = z ^ (z >> np.uint64(33))
    return z


def synthetic_volume(shape: Sequence[int] = (20, 40, 36), seed: int = 0, blobs: int = 4) -> np.ndarray:
    """A synthetic int16 volume: ellipsoids of different levels on a background, plus integer noise.

    Everything is integer arithmetic on a hash of (seed, voxel index), so the volume has the same
    bytes on every machine and library version.

    Args:
        shape: (depth, height, width).
        seed: integer seed.
        blobs: number of ellipsoids.
    Returns:
        int16 array of ``shape``.
    """
    D, H, W = (int(s) for s in shape)
    z, y, x = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    vol = np.full((D, H, W), -800, np.int64)
    for b in range(blobs):
        h = _mix(np.array([seed * 1000 + b * 7 + k for k in range(7)], np.uint64))
        cz, cy, cx = (int(h[0] % D), int(h[1] % H), int(h[2] % W))
        rz, ry, rx = (2 + int(h[3] % max(1, D // 3)), 3 + int(h[4] % max(1, H // 4)), 3 + int(h[5] % max(1, W // 4)))
        level = -100 + int(h[6] % 900)
        inside = ((z - cz) ** 2 * ry * ry * rx * rx + (y - cy) ** 2 * rz * rz * rx * rx
                  + (x - cx) ** 2 * rz * rz * ry * ry) <= rz * rz * ry * ry * rx * rx
        vol[inside] = level
    idx = (z * H + y) * W + x
    noise = (_mix(idx.astype(np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)) % np.uint64(81)).astype(np.int64)
    return (vol + noise - 40).astype(np.int16)


@dataclasses.dataclass
class VolumeResult:
    """What a run of the volume path produced.

    Args:
        image: model input [1, *padded shape] (NumPy float32).
        probs: aggregated probabilities on the resampled grid [classes, *shape] (NumPy float32).
        back: probabilities on the input grid [classes, *input shape] (NumPy float32).
        labels: class per input voxel (int32).
        digests: sha256 per stage (``STAGES``) and "all".
    """

    image: np.ndarray
    probs: np.ndarray
    back: np.ndarray
    labels: np.ndarray
    digests: Dict[str, str]


class VolumePath:
    """Resample a volume to a spacing, run a 3D patch model with Gaussian blending, resample back, label.

    Args:
        model: callable float32 [B, 1, *patch] to probabilities [B, classes, *patch] (default an untrained
            :class:`~truestar.medpath.unet3d.UNet3d` on the CPU: seed 2, zero biases, head gain 30).
        classes: output classes.
        patch: spatial patch shape.
        overlap: patch overlap fraction (default 0.5).
        blend: "gauss" (default), "tent" or "constant".
        target_spacing: spacing to resample to (None keeps the grid).
        window: optional (center, width).
        batch: patches per model call.
        workers: threads running patches.
        align_corners: corner convention of both resamplings (default False).
        ops_device: None for NumPy, or a torch device for the resampling and the aggregation.
    """

    def __init__(self, model: Optional[Callable] = None, classes: int = 3, patch: Tuple[int, ...] = (16, 16, 16),
                 overlap: float = 0.5, blend: str = "gauss", target_spacing: Optional[Sequence] = None,
                 window: Optional[Tuple[float, float]] = None, batch: int = 1, workers: int = 1,
                 align_corners: bool = False, ops_device=None):
        if model is None:
            from .unet3d import UNet3d

            model = UNet3d(classes=classes, patch=patch, seed=2, zero_bias=True, head_gain=30.0)
        self.model, self.classes, self.patch = model, classes, tuple(patch)
        self.overlap, self.blend, self.target_spacing, self.window = overlap, blend, target_spacing, window
        self.batch, self.workers, self.align_corners, self.ops_device = batch, workers, align_corners, ops_device

    def _resample(self, x: np.ndarray, shape) -> np.ndarray:
        if self.ops_device is None:
            return resample(x, shape, "linear", self.align_corners)
        import torch

        t = torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(self.ops_device)
        return resample_torch(t, shape, "linear", self.align_corners).cpu().numpy()

    def run(self, volume: np.ndarray, spacing: Optional[Sequence] = None, order: Optional[Sequence[int]] = None) \
            -> VolumeResult:
        """Run every stage on one volume.

        Args:
            volume: integer voxels [D, H, W].
            spacing: the volume's spacing per axis (needed with ``target_spacing``).
            order: optional patch processing order (a permutation of the patches).
        Returns:
            a :class:`VolumeResult`.
        Raises:
            TS2292: a volume that is not 3D, or a target spacing without the volume's spacing.
        """
        vol = np.asarray(volume)
        if vol.ndim != 3:
            raise PrepError(f"[TS2292] the volume path takes [D, H, W], got shape {vol.shape}")
        d = {"input": _sha(vol)}
        x = vol.astype(np.float32)
        if self.window is not None:
            x = window(x, *self.window)
        shape = tuple(vol.shape)
        if self.target_spacing is not None:
            if spacing is None:
                raise PrepError("[TS2292] a target spacing needs the volume's spacing")
            shape = zoom_shape(vol.shape, spacing, self.target_spacing)
            x = self._resample(x, shape)
        d["resampled"] = _sha(x)
        x, _, _ = zscore(x)
        pad = [(0, max(0, p - n)) for n, p in zip(x.shape, self.patch)]
        if any(b for _, b in pad):
            x = np.pad(x, pad).astype(np.float32)
        img = x[None]
        d["preprocess"] = _sha(img)
        plan = PatchPlan.make(img.shape[1:], self.patch, self.overlap, blend=self.blend)
        probs = infer(img, self.model, plan, self.classes, batch=self.batch, workers=self.workers, order=order,
                      device=self.ops_device)
        if self.ops_device is not None:
            probs = probs.cpu().numpy()
        probs = np.ascontiguousarray(probs[(slice(None),) + tuple(slice(0, n) for n in shape)])
        d["model"] = _sha(probs)
        back = probs if shape == tuple(vol.shape) else self._resample(probs, vol.shape)
        d["back"] = _sha(back)
        lab = label(back)
        d["labels"] = _sha(lab)
        d["all"] = hashlib.sha256("|".join(d[k] for k in STAGES).encode()).hexdigest()
        return VolumeResult(img, probs, back, lab, d)
