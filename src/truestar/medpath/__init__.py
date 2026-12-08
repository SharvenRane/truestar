"""truestar.medpath: a medical imaging inference path with the same bits end to end (docs/MEDPATH.md).

    from truestar.medpath import SegmentationPath

    r = SegmentationPath(batch=4, workers=2).run("image.dcm")
    print(r.digests["all"])          # equal for every thread count, batch, worker count and run

Decode (integer only, uncompressed DICOM), preprocess (fixed formulas, order free sums), a compiled
Truestar model, overlapping patch aggregation by order free sums, and postprocessing with written tie
rules. Research code: it makes no clinical or regulatory claim.

3D (2026-12-07): :class:`VolumePath` resamples a volume to a spacing (linear or nearest, both corner
conventions, written tie rules: :func:`resample`, :func:`resample_torch`), runs a 3D U-Net
(:class:`~truestar.medpath.unet3d.UNet3d`) patch by patch with Gaussian blending (:func:`gauss`), and
resamples back; the resampling and the aggregation give the same bits in NumPy, torch on the CPU and
torch on CUDA.
"""

from . import dicom
from .dicom import DicomImage, DicomInvalidError, DicomUnsupportedError
from .pipeline import PathResult, SegmentationPath
from .post import Box, NonFiniteScoreError, boxes, label, regions, suppress
from .prep import PrepError, osum_all, resize, window, zscore
from .resample import axis_plan, resample, resample_torch, zoom_shape
from .tiles import PatchPlan, SlotAccumulator, TorchSlotAccumulator, gauss, infer, running_sum, starts, tent
from .volume import VolumePath, VolumeResult, synthetic_volume

__all__ = [
    "DicomImage", "DicomInvalidError", "DicomUnsupportedError",
    "PathResult", "SegmentationPath",
    "Box", "NonFiniteScoreError", "boxes", "label", "regions", "suppress",
    "PrepError", "osum_all", "resize", "window", "zscore",
    "PatchPlan", "SlotAccumulator", "infer", "running_sum", "starts", "tent",
    "TorchSlotAccumulator", "gauss", "axis_plan", "resample", "resample_torch", "zoom_shape",
    "VolumePath", "VolumeResult", "synthetic_volume",
]
