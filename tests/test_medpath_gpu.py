"""The GPU half of the medical imaging path (docs/MEDPATH.md, plan 0.4 item 12). Owed: written, not
run on a GPU yet (OWED_GPU.md, "Medical imaging path"). Skips without CUDA (ROCm builds report CUDA).

TRUESTAR_OWED_OUT=file.json writes the aggregation timing against a float16 running sum."""

import json
import os
import time

import numpy as np
import pytest
import torch

from truestar.kernel.ordersum import order_free_sum, order_free_sum_numpy
from truestar.medpath import PatchPlan, SegmentationPath, running_sum
from truestar.medpath.unet import UNet2d

OWED = "owed: needs a CUDA or ROCm GPU (OWED_GPU.md, Medical imaging path)"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason=OWED)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dicom")


def test_model_on_cuda_same_digests_across_batches_and_runs():
    model = UNet2d(patch=(32, 32), executor="cuda", seed=2, zero_bias=True, head_gain=30.0)
    path = SegmentationPath(model=model, patch=(32, 32))
    ref = path.run(os.path.join(DATA, "CT_small.dcm"))
    n = len(PatchPlan.make(ref.image.shape[1:], (32, 32), 0.5).patches())
    rng = np.random.default_rng(0)
    for batch in (1, 4, 16, n):
        path.batch = batch
        for _ in range(2):
            assert path.run(os.path.join(DATA, "CT_small.dcm"), order=list(rng.permutation(n))).digests == ref.digests


def test_slot_aggregation_on_the_gpu_equals_numpy():
    """The order free sum of the slots with torch integer ops on the GPU equals the NumPy definition
    bit for bit (the aggregation can move to the device without changing a bit)."""
    buf = np.random.default_rng(1).standard_normal((3, 128, 128, 4)).astype(np.float32)
    buf[..., 3] *= np.float32(1e-6)
    want = order_free_sum_numpy(buf, axis=-1)
    got = order_free_sum(torch.from_numpy(buf).cuda(), dim=-1).cpu().numpy()
    assert np.array_equal(got.view(np.int32), want.view(np.int32))


def test_aggregation_timing_against_a_float16_running_sum():
    """A measurement, no bound: slot aggregation (order free) against the float16 running sum."""
    plan = PatchPlan.make((512, 512), (128, 128), 0.5)
    rng = np.random.default_rng(2)
    outs = [(idx, st, rng.standard_normal((3, 128, 128)).astype(np.float32)) for idx, st in plan.patches()]
    from truestar.medpath import SlotAccumulator

    t0 = time.perf_counter()
    acc = SlotAccumulator(plan, 3)
    for idx, st, o in outs:
        acc.add(idx, st, o)
    acc.result()
    t_slots = time.perf_counter() - t0
    t0 = time.perf_counter()
    running_sum(plan, outs, 3, np.float16)
    t_f16 = time.perf_counter() - t0
    out = os.environ.get("TRUESTAR_OWED_OUT")
    if out:
        with open(out, "w") as f:
            json.dump({"slots_s": t_slots, "float16_running_s": t_f16, "patches": len(outs)}, f, indent=1)
    assert t_slots > 0 and t_f16 > 0
