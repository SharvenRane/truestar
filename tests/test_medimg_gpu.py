"""The GPU half of the 3D medical imaging op set (docs/MEDPATH.md, MED-RES-6, MED-AGG-4, MED-VOL-1; roadmap
row 04-21). Skips without CUDA (ROCm builds report CUDA).

TRUESTAR_OWED_OUT=file.json writes the record: device, whether the CUDA model stage matched the CPU one
(a measurement, not a promise), and timings.
"""

import json
import os
import time

import numpy as np
import pytest
import torch

from truestar.medpath import (PatchPlan, SlotAccumulator, TorchSlotAccumulator, VolumePath, resample, resample_torch,
                              synthetic_volume)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA or ROCm GPU")
RECORD = {}


def _same(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.dtype == np.float32:
        a, b = a.view(np.int32), b.view(np.int32)
    return a.shape == b.shape and np.array_equal(a, b)


def _write():
    out = os.environ.get("TRUESTAR_OWED_OUT")
    if out:
        RECORD["device"] = torch.cuda.get_device_name(0)
        RECORD["torch"] = torch.__version__
        with open(out, "w") as f:
            json.dump(RECORD, f, indent=1)


def test_cuda_resampling_equals_numpy():
    """MED-RES-6: resample_torch on CUDA equals NumPy for every mode, convention and tie rule, 2D and 3D."""
    rng = np.random.default_rng(0)
    n = 0
    for src in ((3, 9, 14, 17), (2, 33, 41), (1, 40, 48, 44)):
        x = (rng.standard_normal(src) * 300).astype(np.float32)
        xc = torch.from_numpy(x).cuda()
        k = len(src) - 1
        for mode, ac, tie in [("linear", False, "up"), ("linear", True, "up"), ("nearest", False, "up"),
                              ("nearest", False, "down"), ("nearest", True, "up"), ("nearest_asym", False, "up")]:
            for dst in ((18, 7, 17, 64, 5)[:k], (4, 28, 33, 3)[:k], tuple(s * 2 - 1 for s in src[1:])):
                want = resample(x, dst, mode, ac, tie)
                got = resample_torch(xc, dst, mode, ac, tie).cpu().numpy()
                assert _same(got, want), (src, mode, ac, tie, dst)
                n += 1
    RECORD["resample_cases_equal"] = n


def test_cuda_aggregation_equals_numpy():
    """MED-AGG-4: TorchSlotAccumulator on CUDA equals SlotAccumulator, Gaussian 3D and tent 2D."""
    for shape, patch, blend in (((40, 44, 36), (16, 16, 16), "gauss"), ((96, 80), (32, 32), "tent"),
                                ((48, 48, 48), (32, 32, 32), "gauss")):
        plan = PatchPlan.make(shape, patch, 0.5, blend=blend)
        rng = np.random.default_rng(1)
        outs = [(i, s, rng.standard_normal((3,) + patch).astype(np.float32)) for i, s in plan.patches()]
        a = SlotAccumulator(plan, 3)
        b = TorchSlotAccumulator(plan, 3, "cuda")
        for i, s, o in outs:
            a.add(i, s, o)
        for k in rng.permutation(len(outs)):
            i, s, o = outs[k]
            b.add(i, s, torch.from_numpy(o).cuda())
        assert _same(b.result().cpu().numpy(), a.result()), (shape, blend)


@pytest.fixture(scope="module")
def models():
    from truestar.medpath.unet3d import UNet3d

    cpu = UNet3d(patch=(16, 16, 16), seed=2, zero_bias=True, head_gain=30.0)
    cuda = UNet3d(patch=(16, 16, 16), seed=2, zero_bias=True, head_gain=30.0, executor="cuda")
    return cpu, cuda


VOL = dict(shape=(20, 40, 36), spacing=("2.0", "1.0", "1.0"), target=("1.5", "1.5", "1.5"))


def test_cpu_model_with_cuda_ops_equals_the_all_cpu_path(models):
    """MED-VOL-1 MED-RES-6 MED-AGG-4: with the model on the CPU and the resampling and aggregation on CUDA,
    every stage digest equals the all CPU run."""
    cpu, _ = models
    vol = synthetic_volume(VOL["shape"])
    ref = VolumePath(model=cpu, target_spacing=VOL["target"]).run(vol, VOL["spacing"])
    got = VolumePath(model=cpu, target_spacing=VOL["target"], ops_device="cuda", batch=4).run(vol, VOL["spacing"])
    assert got.digests == ref.digests
    RECORD["cpu_digests"] = ref.digests


def test_cuda_model_same_digests_across_batches_orders_and_runs(models):
    """MED-VOL-1: the path with the 3D U-Net and the ops on CUDA gives one digest per stage for patch batches
    1, 3, 8 and all patches, random orders and two runs. Records whether the CUDA model stage equals the CPU
    one (not promised: docs/BITS_SCOPE.md)."""
    cpu, cuda = models
    vol = synthetic_volume(VOL["shape"])
    path = VolumePath(model=cuda, target_spacing=VOL["target"], ops_device="cuda")
    t0 = time.perf_counter()
    ref = path.run(vol, VOL["spacing"])
    RECORD["cuda_first_run_s"] = time.perf_counter() - t0
    n = len(PatchPlan.make(ref.image.shape[1:], (16, 16, 16), 0.5).patches())
    rng = np.random.default_rng(2)
    for batch in (1, 3, 8, n):
        path.batch = batch
        for _ in range(2):
            assert path.run(vol, VOL["spacing"], order=list(rng.permutation(n))).digests == ref.digests, batch
    cref = VolumePath(model=cpu, target_spacing=VOL["target"]).run(vol, VOL["spacing"])
    for k in ("input", "resampled", "preprocess"):
        assert ref.digests[k] == cref.digests[k], k
    RECORD["cuda_digests"] = ref.digests
    RECORD["model_stage_cuda_equals_cpu"] = ref.digests["model"] == cref.digests["model"]
    RECORD["max_abs_probs_cuda_vs_cpu"] = float(np.abs(ref.probs - cref.probs).max())
    RECORD["labels_differing_cuda_vs_cpu"] = int((ref.labels != cref.labels).sum())
    _write()


def test_timings_of_the_exact_ops_against_library_interpolation():
    """A measurement, no bound: exact trilinear resampling on CUDA against torch's trilinear interpolate."""
    x = torch.randn(1, 1, 96, 160, 160, device="cuda")
    dst = (128, 128, 128)
    for _ in range(2):
        resample_torch(x, dst)
        torch.nn.functional.interpolate(x, size=dst, mode="trilinear")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        resample_torch(x, dst)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(10):
        torch.nn.functional.interpolate(x, size=dst, mode="trilinear")
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    RECORD["exact_trilinear_ms"] = (t1 - t0) * 100
    RECORD["torch_trilinear_ms"] = (t2 - t1) * 100
    _write()
    assert t1 > t0 and t2 > t1
