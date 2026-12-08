"""The medical imaging inference path end to end: decode, preprocess, model, aggregate, postprocess.

Docs: docs/MEDPATH.md. Author: Sharven Rane, 2026-12-06. Plan 0.4 item 12.

Each stage is built so its output bits do not depend on thread counts, patch batch sizes, worker
counts or the order patches finish: integer decoding, fixed formula preprocessing with order free
sums, a compiled Truestar model (batch invariant, one reduction order), slot aggregation with the
order free sum, and postprocessing with written tie rules. :meth:`SegmentationPath.run` returns a
sha256 per stage, so a difference between two runs names the first stage that moved.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import dicom
from .post import Box, boxes, label, suppress
from .prep import PrepError, resize, window, zscore
from .tiles import PatchPlan, infer


def _sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


@dataclasses.dataclass
class PathResult:
    """What a run of the path produced.

    Args:
        stored: decoded stored values [frames, rows, cols].
        image: model input [channels, *shape] after preprocessing.
        probs: aggregated class probabilities [classes, *shape].
        labels: class per voxel [*shape].
        boxes: kept boxes after suppression.
        digests: sha256 per stage: "decode", "preprocess", "model", "labels", "boxes", and "all".
    """

    stored: np.ndarray
    image: np.ndarray
    probs: np.ndarray
    labels: np.ndarray
    boxes: List[Box]
    digests: Dict[str, str]


def _box_bytes(bs: Sequence[Box]) -> np.ndarray:
    rows = []
    for b in bs:
        rows.append(list(b.lo) + list(b.hi) + [b.cls, int(np.float32(b.score).view(np.int32)), b.voxels])
    return np.asarray(rows, np.int64).reshape(len(bs), -1) if rows else np.zeros((0, 0), np.int64)


class SegmentationPath:
    """Decode a DICOM image, preprocess it, run a patch model with overlap, label and box the result.

    Args:
        model: callable float32 [B, C, *patch] to float32 probabilities [B, classes, *patch] (default
            a :class:`~truestar.medpath.unet.UNet2d` on the CPU with seeded demo weights: seed 2,
            zero biases, head gain 30; untrained, so its labels mean nothing clinically).
        classes: output classes of the model.
        patch: spatial patch shape.
        overlap: patch overlap fraction (default 0.5).
        window: (center, width) applied to the modality values, "file" for the file's own window,
            or None for none (default "file", falling back to none when the file has no window).
        size: resize the image to this spatial shape first (default None, keep).
        batch: patches per model call.
        workers: threads running patches.
        iou: suppression threshold.
    """

    def __init__(self, model: Optional[Callable] = None, classes: int = 3, patch: Tuple[int, ...] = (64, 64),
                 overlap: float = 0.5, window: Union[None, str, Tuple[float, float]] = "file",
                 size: Optional[Tuple[int, ...]] = None, batch: int = 1, workers: int = 1, iou: float = 0.5):
        if model is None:
            from .unet import UNet2d

            model = UNet2d(classes=classes, patch=patch, seed=2, zero_bias=True, head_gain=30.0)
        self.model, self.classes, self.patch = model, classes, tuple(patch)
        self.overlap, self.window, self.size = overlap, window, size
        self.batch, self.workers, self.iou = batch, workers, iou

    def preprocess(self, img: dicom.DicomImage) -> np.ndarray:
        """Modality values of the first frame, windowed, resized, z scored, padded to the patch: [1, *shape].

        Args:
            img: the decoded image (:class:`DicomImage`).
        """
        x = img.modality_values()[0]
        w = img.window if self.window == "file" else self.window
        if w is not None:
            x = window(x, *w)
        if self.size is not None:
            x = resize(x, self.size)
        x, _, _ = zscore(x)
        pad = [(0, max(0, p - n)) for n, p in zip(x.shape, self.patch)]
        if any(b for _, b in pad):
            x = np.pad(x, pad).astype(np.float32)
        return x[None]

    def run(self, src, order: Optional[Sequence[int]] = None) -> PathResult:
        """Run every stage on one DICOM file (path or bytes) or a decoded :class:`~truestar.medpath.dicom.DicomImage`.

        Args:
            src: the input.
            order: optional patch processing order (a permutation), to show order freedom.
        Returns:
            a :class:`PathResult` with a digest per stage.
        """
        img = src if isinstance(src, dicom.DicomImage) else dicom.read(src)
        d = {"decode": _sha(img.stored)}
        x = self.preprocess(img)
        d["preprocess"] = _sha(x)
        plan = PatchPlan.make(x.shape[1:], self.patch, self.overlap)
        probs = infer(x, self.model, plan, self.classes, batch=self.batch, workers=self.workers, order=order)
        d["model"] = _sha(probs)
        lab = label(probs)
        d["labels"] = _sha(lab)
        kept = suppress(boxes(lab, probs), self.iou)
        d["boxes"] = _sha(_box_bytes(kept))
        d["all"] = hashlib.sha256("|".join(d[k] for k in ("decode", "preprocess", "model", "labels", "boxes"))
                                  .encode()).hexdigest()
        return PathResult(img.stored, x, probs, lab, kept, d)
