"""The 3D medical imaging op set (docs/MEDPATH.md, rules MED-RES-*, MED-AGG-*, MED-VOL-*; plan 0.4 item 12,
roadmap row 04-21): resampling with written tie rules, Gaussian blended patch aggregation, and a 3D U-Net
path on a synthetic volume, each with fixed bits.

CPU tests. Each fails on the base commit e7d67f20 (no truestar.medpath.resample, gauss, VolumePath or
UNet3d there). The GPU half is tests/test_medimg_gpu.py. Every rule id in docs/MEDPATH.md is named by at
least one test docstring here (test_every_med_rule_has_a_test).
"""

import hashlib
import itertools
import os
import re
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from truestar.codes import ts_code_of
from truestar.medpath import (PatchPlan, PrepError, SlotAccumulator, TorchSlotAccumulator, VolumePath, axis_plan,
                              gauss, infer, resample, resample_torch, resize, running_sum, synthetic_volume,
                              zoom_shape)
from truestar.medpath.tiles import divide_by_weight

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.int32) if a.dtype == np.float32 else a


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(_bits(a), _bits(b))


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ----------------------------------------------------------------------------- resampling: index rules


def _exact_plan(n_in, n_out, mode, ac, tie):
    """Independent reference from Fractions."""
    if mode == "nearest_asym":
        return [Fraction(i * n_in, n_out).__floor__() for i in range(n_out)]
    out = []
    for i in range(n_out):
        if ac:
            s = Fraction(0) if n_out == 1 else Fraction(i * (n_in - 1), n_out - 1)
        else:
            s = Fraction(2 * i + 1, 2) * Fraction(n_in, n_out) - Fraction(1, 2)
        s = min(max(s, Fraction(0)), Fraction(n_in - 1))
        i0 = s.__floor__()
        r = s - i0
        if mode == "linear":
            out.append((i0, min(i0 + 1, n_in - 1), r))
        else:
            up = r > Fraction(1, 2) or (r == Fraction(1, 2) and tie == "up")
            out.append(min(i0 + int(up), n_in - 1))
    return out


@pytest.mark.parametrize("mode,ac,tie", [("linear", False, "up"), ("linear", True, "up"), ("nearest", False, "up"),
                                         ("nearest", False, "down"), ("nearest", True, "up"), ("nearest", True, "down"),
                                         ("nearest_asym", False, "up")])
def test_axis_plan_is_the_exact_fraction(mode, ac, tie):
    """MED-RES-1 MED-RES-2 MED-RES-3 MED-RES-5: positions, clamping, neighbours and ties equal the Fraction
    reference for every size pair 1 to 40, and t is the correctly rounded float32 of the remainder."""
    for n_in, n_out in itertools.product(range(1, 41), repeat=2):
        want = _exact_plan(n_in, n_out, mode, ac, tie)
        got = axis_plan(n_in, n_out, mode, ac, tie)
        if mode == "linear":
            i0, i1, t = got
            assert [int(v) for v in i0] == [w[0] for w in want], (n_in, n_out)
            assert [int(v) for v in i1] == [w[1] for w in want], (n_in, n_out)
            # correctly rounded float32 of r: the float32 nearest to r, half to even (r has a small denominator)
            for tv, w in zip(t, want):
                r = w[2]
                lo = np.float32(float(r))
                cands = [np.nextafter(lo, np.float32(-1)), lo, np.nextafter(lo, np.float32(2))]
                best = min(cands, key=lambda c: (abs(Fraction(float(c)) - r), int(np.float32(c).view(np.int32)) & 1))
                assert tv == best and tv.dtype == np.float32, (n_in, n_out, r)
        else:
            assert [int(v) for v in got[0]] == want, (n_in, n_out)


def test_nearest_tie_rules():
    """MED-RES-5: a position exactly halfway between two inputs picks the higher one with tie="up" (the
    default) and the lower one with tie="down"; ties happen in practice (every output of a halving)."""
    # half pixel: 4 -> 2 samples 0.5 and 2.5
    assert axis_plan(4, 2, "nearest", False, "up")[0].tolist() == [1, 3]
    assert axis_plan(4, 2, "nearest", False, "down")[0].tolist() == [0, 2]
    # align corners: 2 -> 3 samples 0, 0.5, 1
    assert axis_plan(2, 3, "nearest", True, "up")[0].tolist() == [0, 1, 1]
    assert axis_plan(2, 3, "nearest", True, "down")[0].tolist() == [0, 0, 1]
    # no tie: both rules agree
    assert axis_plan(5, 3, "nearest", False, "up")[0].tolist() == axis_plan(5, 3, "nearest", False, "down")[0].tolist()
    # torch's nearest-exact rounds half up too
    x = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4)
    assert F.interpolate(x, size=2, mode="nearest-exact")[0, 0].long().tolist() == [1, 3]


def test_library_nearest_picks_the_other_neighbour_for_some_sizes():
    """MED-RES-1 MED-RES-5: why the indices are exact. torch computes i * scale in floating point and, for
    these size pairs, picks a different input than the exact rule; axis_plan picks the exact one."""
    asym_off = nexact_off = 0
    for n_in, n_out in itertools.product(range(1, 70), repeat=2):
        x = torch.arange(n_in, dtype=torch.float32).reshape(1, 1, n_in)
        a = F.interpolate(x, size=n_out, mode="nearest")[0, 0].long().numpy()
        b = F.interpolate(x, size=n_out, mode="nearest-exact")[0, 0].long().numpy()
        asym_off += not np.array_equal(a, axis_plan(n_in, n_out, "nearest_asym")[0])
        nexact_off += not np.array_equal(b, axis_plan(n_in, n_out, "nearest")[0])
    assert asym_off > 0 and nexact_off > 0
    assert axis_plan(26, 22, "nearest_asym")[0].tolist() == _exact_plan(26, 22, "nearest_asym", False, "up")


def test_bad_resample_settings_are_refused():
    """MED-RES-9: an unknown mode or tie rule, a size outside 1 to 2**27 - 1, a target of the wrong rank, linear
    on a non float32 torch tensor and nearest_asym with align corners are refused with TS2292."""
    bad = [lambda: axis_plan(4, 2, "cubic"), lambda: axis_plan(4, 2, "nearest", tie="even"),
           lambda: axis_plan(4, 0), lambda: axis_plan(1 << 27, 2), lambda: axis_plan(4, 2, "nearest_asym", True),
           lambda: resample(np.zeros((3, 3), np.float32), (2, 2, 2)),
           lambda: resample_torch(torch.zeros(3, 3, dtype=torch.float64), (2, 2))]
    for f in bad:
        with pytest.raises(PrepError) as e:
            f()
        assert ts_code_of(e.value) == "TS2292"


# ----------------------------------------------------------------------------- resampling: values


@pytest.mark.parametrize("ac", [False, True])
@pytest.mark.parametrize("src,dst", [((7, 9, 11), (10, 5, 16)), ((5, 6, 7), (5, 12, 3)), ((12, 13), (25, 6))])
def test_linear_is_close_to_float64_and_follows_its_formula(ac, src, dst):
    """MED-RES-4: each output is a + t * (b - a) in float32, one axis at a time from the last, and within
    1e-6 times the largest input of torch's float64 interpolation."""
    rng = np.random.default_rng(len(src) * 10 + ac)
    x = rng.standard_normal((2,) + src).astype(np.float32)
    got = resample(x, dst, "linear", ac)
    mode = "trilinear" if len(src) == 3 else "bilinear"
    want = F.interpolate(torch.from_numpy(x.astype(np.float64))[None], size=dst, mode=mode, align_corners=ac)[0].numpy()
    assert got.dtype == np.float32 and got.shape == (2,) + dst
    assert np.abs(got.astype(np.float64) - want).max() <= 1e-6 * np.abs(x).max()
    # the written formula, by hand, axis by axis
    y = x
    for j in range(len(dst) - 1, -1, -1):
        ax = y.ndim - len(dst) + j
        if y.shape[ax] == dst[j]:
            continue
        i0, i1, t = axis_plan(y.shape[ax], dst[j], "linear", ac)
        a, b = np.take(y, i0, axis=ax), np.take(y, i1, axis=ax)
        sh = [1] * y.ndim
        sh[ax] = dst[j]
        t = t.reshape(sh)
        y = (a + t * (b - a)).astype(np.float32)
    assert _same(got, y)


def test_half_pixel_linear_equals_the_2d_path_resize():
    """MED-RES-4: linear with align_corners False is bit identical to medpath.prep.resize (the 2D path)."""
    x = np.random.default_rng(3).standard_normal((1, 37, 29)).astype(np.float32)
    for shape in ((64, 64), (20, 50), (37, 11)):
        assert _same(resample(x, shape), resize(x, shape))


@pytest.mark.parametrize("threads", [1, 4])
def test_torch_resampling_equals_numpy_bit_for_bit(threads):
    """MED-RES-6: resample_torch on the CPU at 1 and 4 threads equals resample, every mode and convention."""
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        rng = np.random.default_rng(4)
        x = (rng.standard_normal((3, 9, 14, 17)) * 100).astype(np.float32)
        for mode, ac, tie in [("linear", False, "up"), ("linear", True, "up"), ("nearest", False, "up"),
                              ("nearest", True, "down"), ("nearest_asym", False, "up")]:
            for dst in ((18, 7, 17), (4, 28, 33), (9, 14, 5)):
                want = resample(x, dst, mode, ac, tie)
                got = resample_torch(torch.from_numpy(x), dst, mode, ac, tie).numpy()
                assert _same(got, want), (mode, ac, tie, dst)
    finally:
        torch.set_num_threads(old)


def test_nearest_copies_input_bits():
    """MED-RES-7: nearest outputs are copies: -0.0, NaN payloads and integer label maps keep their bits."""
    x = np.array([[-0.0, np.float32(np.nan), 1.5, np.inf]], np.float32)
    x.view(np.int32)[0, 1] = 0x7FC01234
    y = resample(x, (9,), "nearest")
    assert set(_bits(y).ravel().tolist()) <= set(_bits(x).ravel().tolist())
    assert 0x7FC01234 in _bits(y).tolist()[0] and int(np.int32(np.float32(-0.0).view(np.int32))) in _bits(y).tolist()[0]
    lab = np.random.default_rng(5).integers(0, 4, (6, 7, 8)).astype(np.int16)
    z = resample(lab, (12, 3, 8), "nearest", tie="down")
    assert z.dtype == np.int16 and set(np.unique(z)) <= set(np.unique(lab))
    assert _same(resample_torch(torch.from_numpy(lab), (12, 3, 8), "nearest", tie="down").numpy(), z)


def test_zoom_shape_is_exact():
    """MED-RES-8: target sizes are round_half_even(n spacing / target) from exact decimal fractions."""
    assert zoom_shape((20, 40, 36), (2.0, 1.0, 1.0), (1.5, 1.5, 1.5)) == (27, 27, 24)
    assert zoom_shape((5, 7, 3), ("1", "1", "1"), ("2", "2", "2")) == (2, 4, 2)       # 2.5 -> 2, 3.5 -> 4, 1.5 -> 2
    assert zoom_shape((10,), (0.7,), (0.1,)) == (70,)      # 10 * 0.7 / 0.1 is 69.99999999999999 in float64
    assert zoom_shape((1,), ("0.1",), ("5",)) == (1,)


# ----------------------------------------------------------------------------- Gaussian weights and aggregation


GAUSS_16_8 = [1, 1, 6, 20, 55, 117, 193, 248, 248, 193, 117, 55, 20, 6, 1, 1]


def test_gauss_weights_are_pinned_integers():
    """MED-AGG-1: integer Gaussian weights from 60 digit decimal arithmetic: pinned values, symmetric, the
    center 2**bits for odd patches, at least 1, within 1 of the float formula, product exact in float32."""
    assert gauss(16, (1, 8), 8).tolist() == GAUSS_16_8
    for p in (1, 2, 5, 16, 17, 32, 96):
        for bits in (8, 12):
            w = gauss(p, (1, 8), bits)
            assert w.dtype == np.int64 and np.array_equal(w, w[::-1]) and w.min() >= 1 and w.max() <= 1 << bits
            if p % 2:
                assert w[p // 2] == 1 << bits
            c, s = (p - 1) / 2, p / 8
            f = np.round((1 << bits) * np.exp(-((np.arange(p) - c) ** 2) / (2 * s * s)))
            assert np.abs(w - np.maximum(f, 1)).max() <= 1
    plan = PatchPlan.make((40, 40, 40), (16, 16, 16), 0.5, blend="gauss")
    w = plan.weight()
    assert w.max() <= 1 << 24 and np.array_equal(w.astype(np.float32).astype(np.int64), w)
    assert _sha(w) == _sha(np.multiply.outer(np.multiply.outer(np.array(GAUSS_16_8), GAUSS_16_8), GAUSS_16_8))
    assert PatchPlan.make((40, 40), (16, 16), 0.5, blend="gauss").axis_weights(0).max() == gauss(16, (1, 8), 12).max()
    with pytest.raises(PrepError):
        gauss(8, (0, 8))
    with pytest.raises(PrepError):
        PatchPlan.make((40, 40), (16, 16), 0.5, blend="cosine")


def test_default_plans_keep_their_meaning():
    """MED-AGG-1: blend defaults keep the 2D path's plans: weighted means tent, weighted=False means constant."""
    a = PatchPlan.make((64, 64), (32, 32), 0.5)
    b = PatchPlan.make((64, 64), (32, 32), 0.5, weighted=False)
    assert a.blend == "tent" and a.weighted and b.blend == "constant" and not b.weighted
    assert a == PatchPlan.make((64, 64), (32, 32), 0.5, blend="tent")


def _outs(plan, channels, seed):
    rng = np.random.default_rng(seed)
    return [(idx, st, rng.standard_normal((channels,) + plan.patch).astype(np.float32)) for idx, st in plan.patches()]


def _accumulate(plan, outs, channels, order, cls=SlotAccumulator, **kw):
    acc = cls(plan, channels, **kw)
    for k in order:
        acc.add(*outs[k])
    r = acc.result()
    return r.numpy() if isinstance(r, torch.Tensor) else r


def test_gauss_aggregation_is_order_free_and_close_to_float64():
    """MED-AGG-2 MED-AGG-3 MED-AGG-5: 3D Gaussian blending: the same bits for 6 patch orders, within 1e-6 of the
    float64 weighted mean, and equal to the written formula (one multiply, order free slot sum, divide)."""
    plan = PatchPlan.make((24, 28, 20), (16, 16, 16), 0.5, blend="gauss")
    outs = _outs(plan, 2, 7)
    n = len(outs)
    ref = _accumulate(plan, outs, 2, range(n))
    rng = np.random.default_rng(8)
    for _ in range(5):
        assert _same(_accumulate(plan, outs, 2, rng.permutation(n)), ref)
    w = plan.weight().astype(np.float64)
    num = np.zeros((2,) + plan.shape)
    den = np.zeros(plan.shape)
    for idx, st, o in outs:
        sl = tuple(slice(s, s + p) for s, p in zip(st, plan.patch))
        num[(slice(None),) + sl] += o.astype(np.float64) * w
        den[sl] += w
    assert np.abs(ref - num / den).max() <= 1e-6
    # the formula
    from truestar.kernel.ordersum import order_free_sum_numpy

    buf = np.zeros((2,) + plan.shape + (plan.n_slots,), np.float32)
    wsum = np.zeros(plan.shape, np.int64)
    wf = plan.weight().astype(np.float32)
    for idx, st, o in outs:
        sl = tuple(slice(s, s + p) for s, p in zip(st, plan.patch))
        buf[(slice(None),) + sl + (plan.slot(idx),)] = o * wf
        wsum[sl] += plan.weight()
    want = (order_free_sum_numpy(buf, -1).astype(np.float64) / wsum.astype(np.float64)).astype(np.float32)
    assert _same(ref, want)


def test_gauss_weight_sums_exceed_float32_and_the_division_is_fixed():
    """MED-AGG-3: in 3D with Gaussian weights some weight sums are not float32 numbers (so dividing by
    float32(W) would add a rounding); round32(round64(S / W)) is used, and below 2**24 it equals the plain
    float32 division of the 2D path."""
    plan = PatchPlan.make((24, 28, 20), (16, 16, 16), 0.5, blend="gauss")
    wsum = np.zeros(plan.shape, np.int64)
    for idx, st in plan.patches():
        wsum[tuple(slice(s, s + p) for s, p in zip(st, plan.patch))] += plan.weight()
    assert wsum.max() > 1 << 24 and not np.array_equal(wsum.astype(np.float32).astype(np.int64), wsum)
    rng = np.random.default_rng(9)
    tot = (rng.standard_normal(100000) * 1e3).astype(np.float32)
    w = rng.integers(1, 1 << 24, 100000)
    assert _same(divide_by_weight(tot, w), (tot / w.astype(np.float32)).astype(np.float32))


def test_the_usual_float32_running_sum_with_gauss_weights_changes_with_order():
    """MED-AGG-5: the motivating failure: a float32 running sum of the same Gaussian weighted patches in two
    orders gives other bits; the slot aggregation does not."""
    plan = PatchPlan.make((24, 28, 20), (16, 16, 16), 0.5, blend="gauss")
    outs = _outs(plan, 2, 10)
    a = running_sum(plan, outs, 2, np.float32)
    b = running_sum(plan, outs[::-1], 2, np.float32)
    assert not _same(a, b)
    assert _same(_accumulate(plan, outs, 2, range(len(outs))), _accumulate(plan, outs, 2, range(len(outs))[::-1]))


def test_torch_accumulator_equals_numpy_on_the_cpu():
    """MED-AGG-4: TorchSlotAccumulator on the CPU equals SlotAccumulator bit for bit, for every blend, 2D and 3D."""
    for shape, patch in (((24, 28, 20), (16, 16, 16)), ((70, 50), (32, 32))):
        for blend in ("gauss", "tent", "constant"):
            plan = PatchPlan.make(shape, patch, 0.5, blend=blend)
            outs = _outs(plan, 3, 11)
            order = list(np.random.default_rng(12).permutation(len(outs)))
            want = _accumulate(plan, outs, 3, range(len(outs)))
            got = _accumulate(plan, outs, 3, order, TorchSlotAccumulator, device="cpu")
            assert _same(got, want), (shape, blend)


def test_infer_bits_ignore_batch_workers_order_and_aggregation_device():
    """MED-AGG-5 MED-AGG-4: infer with Gaussian blending gives the same bits for batch sizes, worker counts,
    orders, and with the aggregation in torch on the CPU."""
    rng = np.random.default_rng(13)
    img = rng.standard_normal((1, 20, 24, 20)).astype(np.float32)
    plan = PatchPlan.make(img.shape[1:], (8, 8, 8), 0.5, blend="gauss")
    k = rng.standard_normal((2, 1)).astype(np.float32)

    def model(x):                     # rows independent of the batch: a channel mix and a tanh
        return np.tanh(np.einsum("oc,bc...->bo...", k, x)).astype(np.float32)

    n = len(plan.patches())
    ref = infer(img, model, plan, 2)
    for batch, workers in ((1, 3), (5, 2), (n, 1), (3, 4)):
        order = list(rng.permutation(n))
        assert _same(infer(img, model, plan, 2, batch=batch, workers=workers, order=order), ref)
    t = infer(img, model, plan, 2, batch=4, workers=2, device="cpu")
    assert isinstance(t, torch.Tensor) and _same(t.numpy(), ref)


# ----------------------------------------------------------------------------- the 3D U-Net path


def test_synthetic_volume_is_pinned():
    """MED-VOL-2: the synthetic volume is integer arithmetic on a hash, so its bytes are the same everywhere."""
    v = synthetic_volume((20, 40, 36), seed=0)
    assert v.dtype == np.int16 and v.shape == (20, 40, 36) and len(np.unique(v)) > 50
    assert _sha(v) == SYN_SHA
    assert not np.array_equal(v, synthetic_volume((20, 40, 36), seed=1))


SYN_SHA = "2d743232de2ead433084b8162c0b6f6802e6adb13d7c0bb1442f5401fe5cbcc3"
PIN = {"input": "71b4af2ff9ccb73c912a23971d272ee5801a1a751bba18cb5cda3b66ab1cdee1",
       "resampled": "0196e527ce7e1a09397fe49b285a5d30479a2fc608144bec751912445ccf2109",
       "preprocess": "4a3802608551d4e5bdff1c1873a0ae60c20c8d1e20a26d21ebcd3b90b764114b"}


def _set_threads(n):
    import numba

    numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def unet3d():
    from truestar.medpath.unet3d import UNet3d

    return UNet3d(patch=(16, 16, 16), seed=2, zero_bias=True, head_gain=30.0)


def test_unet3d_is_verified_batch_invariant_and_refuses_bad_patches(unet3d):
    """MED-VOL-1: the 3D U-Net compiles to one program checked against float64 on its first call, and a patch
    alone has the bits it has inside a batch."""
    from truestar.medpath.unet3d import UNet3d

    x = np.random.default_rng(14).standard_normal((3, 1, 16, 16, 16)).astype(np.float32)
    y = unet3d(x)
    assert y.shape == (3, 3, 16, 16, 16) and unet3d.executor.programs[0].verified
    assert np.allclose(y.sum(1), 1.0, atol=1e-5)
    for i in range(3):
        assert _same(unet3d(x[i:i + 1])[0], y[i])
    with pytest.raises(PrepError):
        UNet3d(patch=(16, 16, 10))


def test_volume_path_same_bits_across_threads_batches_workers_orders_and_runs(unet3d):
    """MED-VOL-1: the whole 3D path (resample to a spacing, z score, 3D U-Net with Gaussian blending, resample
    back, label) gives one digest per stage at thread counts 1 to 4, patch batches 1 to all, 1 to 4 workers,
    random orders and repeated runs; with the resampling and aggregation in torch on the CPU too. The
    input, resampled and preprocess stages are pinned (integer and fixed order IEEE arithmetic only)."""
    vol = synthetic_volume((20, 40, 36), seed=0)
    path = VolumePath(model=unet3d, target_spacing=("1.5", "1.5", "1.5"))
    spacing = ("2.0", "1.0", "1.0")
    old = (__import__("numba").get_num_threads(), torch.get_num_threads())
    try:
        _set_threads(1)
        ref = path.run(vol, spacing)
        assert ref.probs.shape == (3, 27, 27, 24) and ref.back.shape == (3, 20, 40, 36)
        for k, v in PIN.items():
            assert ref.digests[k] == v, k
        n = len(PatchPlan.make(ref.image.shape[1:], (16, 16, 16), 0.5).patches())
        rng = np.random.default_rng(15)
        for threads, batch, workers in ((2, 3, 1), (4, 1, 3), (3, n, 2), (1, 2, 4)):
            _set_threads(threads)
            path.batch, path.workers = batch, workers
            assert path.run(vol, spacing, order=list(rng.permutation(n))).digests == ref.digests, (threads, batch)
        path.ops_device = "cpu"
        assert path.run(vol, spacing).digests == ref.digests
        assert len(np.unique(ref.labels)) > 1
    finally:
        __import__("numba").set_num_threads(old[0])
        torch.set_num_threads(old[1])


def test_every_med_rule_has_a_test():
    """Every MED-* rule id defined in docs/MEDPATH.md is named by a test docstring in this file, and every id
    named here is defined there."""
    doc = open(os.path.join(ROOT, "docs", "MEDPATH.md"), encoding="utf-8").read()
    defined = set(re.findall(r"\*\*\[(MED-[A-Z]+-\d+)\]\*\*", doc))
    src = open(os.path.abspath(__file__), encoding="utf-8").read()
    named = set(re.findall(r"MED-[A-Z]+-\d+", src.split("def test_every_med_rule_has_a_test")[0]))
    assert defined and defined == named, (defined - named, named - defined)
