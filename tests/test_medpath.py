"""truestar.medpath: the medical imaging inference path with the same bits end to end (docs/MEDPATH.md,
plan 0.4 item 12).

CPU tests on the public NEMA WG04 sample images in tests/data/dicom (SOURCE.md) and on synthetic files
written by the module's own writer. Each test fails on the base commit (no truestar.medpath there).
The GPU half is tests/test_medpath_gpu.py, owed (OWED_GPU.md).
"""

import itertools
import os
import struct

import numpy as np
import pytest
import torch

from truestar.codes import ts_code_of
from truestar.medpath import (Box, DicomInvalidError, DicomUnsupportedError, NonFiniteScoreError, PatchPlan, PrepError,
                              SegmentationPath, dicom, infer, label, regions, resize, running_sum, suppress, window,
                              zscore)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dicom")
CT = os.path.join(DATA, "CT_small.dcm")
MR = os.path.join(DATA, "MR_small.dcm")

# sha256 of the decoded stored values and of the preprocessed model input. Both stages are integer or
# fixed order IEEE float32 arithmetic with order free sums, so these are the same on every machine.
GOLD = {
    CT: ("df61a60dfc368c1da244f035ce15d34d67c2254d5c4ec039bc09e939ac413ce1",
         "4a12e26bbb961a93663079f691d10705f658233c5a428c6bb5a0b01c8388c40a"),
    MR: ("b8d9a6cee6ff2ea9edbe8b476e54b80cfab8c6a15aff4d431b6c38840a20f7df",
         "16fb650e1f698c8d37c87fd77b29f9b3bfdc6134783ce2b0e2c2c0fe429c7285"),
}


def _sha(a):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ----------------------------------------------------------------------------- decode


@pytest.mark.parametrize("path,shape,modality", [(CT, (1, 128, 128), "CT"), (MR, (1, 64, 64), "MR")])
def test_public_samples_decode(path, shape, modality):
    d = dicom.read(path)
    assert d.transfer_syntax == dicom.EXPLICIT_LE and d.stored.shape == shape and d.attrs["Modality"] == modality
    assert d.attrs["BitsAllocated"] == 16 and d.attrs["PixelRepresentation"] == 1
    # independent of the parser: find the Pixel Data element by its bytes and read it directly
    raw = open(path, "rb").read()
    at = raw.find(b"\xe0\x7f\x10\x00OW\x00\x00")
    n = struct.unpack_from("<I", raw, at + 8)[0]
    direct = np.frombuffer(raw, "<i2", n // 2, at + 12).astype(np.int32).reshape(shape)
    assert np.array_equal(direct, d.stored)
    assert _sha(d.stored) == GOLD[path][0]


def test_public_ct_modality_values():
    d = dicom.read(CT)
    assert d.slope == 1.0 and d.intercept == -1024.0
    hu = d.modality_values()
    assert hu.dtype == np.float32 and np.array_equal(hu, (d.stored - 1024).astype(np.float32))
    assert d.spacing == (0.661468, 0.661468)
    assert dicom.read(MR).window == (600.0, 1600.0)


@pytest.mark.parametrize("ts", sorted(dicom.SUPPORTED))
@pytest.mark.parametrize("seq", [False, True])
def test_every_supported_transfer_syntax_round_trips(ts, seq):
    img = ((np.arange(60, dtype=np.int64).reshape(3, 4, 5) * 37) % 4000 - 2000).astype(np.int16)
    b = dicom.write(None, img, transfer_syntax=ts, with_sequence=seq, slope=2.0, intercept=-1024, window=(40, 400))
    d = dicom.read(b)
    assert d.transfer_syntax == ts and np.array_equal(d.stored, img)
    assert (d.slope, d.intercept, d.window) == (2.0, -1024.0, (40.0, 400.0))


def test_stored_bits_masks_and_sign_extends():
    v = np.array([[-2048, 2047, -1, 0, 5]], np.int16)
    assert np.array_equal(dicom.read(dicom.write(None, v, bits_stored=12)).stored[0], v)
    u = np.array([[0, 255, 17]], np.uint8)
    assert np.array_equal(dicom.read(dicom.write(None, u)).stored[0], u)
    w = np.array([[0, 4095, 65535]], np.uint16)
    assert np.array_equal(dicom.read(dicom.write(None, w)).stored[0], w)
    bare = dicom.write(None, v, preamble=False)
    assert np.array_equal(dicom.read(bare).stored[0], v)


def test_unsupported_and_invalid_files_are_refused():
    img = np.zeros((4, 4), np.int16)
    with pytest.raises(DicomUnsupportedError) as e:
        dicom.read(dicom.write(None, img, transfer_syntax="1.2.840.10008.1.2.4.50"))   # JPEG baseline
    assert ts_code_of(e.value) == "TS2290"
    # encapsulated pixel data: Pixel Data with undefined length
    good = dicom.write(None, img)
    at = good.find(b"\xe0\x7f\x10\x00OW")
    enc = good[:at] + b"\xe0\x7f\x10\x00OB\x00\x00" + b"\xff\xff\xff\xff" + b"\xfe\xff\x00\xe0\x00\x00\x00\x00" \
        + b"\xfe\xff\xdd\xe0\x00\x00\x00\x00"
    with pytest.raises(DicomUnsupportedError):
        dicom.read(enc)
    with pytest.raises(DicomInvalidError) as e:
        dicom.read(good[:-7])                         # truncated
    assert ts_code_of(e.value) == "TS2291"
    with pytest.raises(DicomInvalidError):
        dicom.read(b"\x89PNG\r\n\x1a\n" + b"\x00" * 300)


# ----------------------------------------------------------------------------- preprocess


def test_window_and_resize():
    x = np.float32([-1000, -160, 40, 240, 3000])
    assert np.array_equal(window(x, 40, 400), np.float32([0, 0, 0.5, 1, 1]))
    with pytest.raises(PrepError) as e:
        window(x, 0, 0)
    assert ts_code_of(e.value) == "TS2292"
    img = np.random.default_rng(0).standard_normal((1, 1, 37, 23)).astype(np.float32)
    for shape in ((64, 64), (20, 11), (37, 50)):
        ours = resize(img, shape)
        ref = torch.nn.functional.interpolate(torch.from_numpy(img).double(), size=shape, mode="bilinear",
                                              align_corners=False).numpy()
        assert np.abs(ours - ref).max() < 2e-6


def test_zscore_bits_do_not_depend_on_pixel_order():
    x = (np.random.default_rng(1).standard_normal((96, 80)) * 300 + 40).astype(np.float32)
    z, mean, std = zscore(x)
    assert abs(mean - x.astype(np.float64).mean()) < 1e-3 and abs(std - x.astype(np.float64).std()) < 1e-3
    perm = np.random.default_rng(2).permutation(x.size)
    zp, mp, sp = zscore(x.reshape(-1)[perm])
    assert (mp, sp) == (mean, std)
    assert np.array_equal(zp.view(np.int32), z.reshape(-1)[perm].view(np.int32))


# ----------------------------------------------------------------------------- patch aggregation


@pytest.mark.parametrize("shape,patch,overlap", [((128, 128), (64, 64), 0.5), ((100, 75), (32, 48), 0.5),
                                                 ((50, 41), (16, 16), 0.75), ((20, 19, 17), (8, 8, 8), 0.5),
                                                 ((64,), (64,), 0.5)])
def test_slots_never_collide(shape, patch, overlap):
    plan = PatchPlan.make(shape, patch, overlap)
    seen = {}
    for idx, st in plan.patches():
        k = plan.slot(idx)
        for v in itertools.product(*[range(s, s + p) for s, p in zip(st, patch)]):
            assert seen.setdefault((v, k), idx) == idx, (v, k)
    covered = np.zeros(shape, bool)
    for _, st in plan.patches():
        covered[tuple(slice(s, s + p) for s, p in zip(st, patch))] = True
    assert covered.all()


def _fake_model(x):
    # rows independent of the batch; three channels with different scales so sums round
    a = np.sin(x * np.float32(3.1)).astype(np.float32)
    return np.concatenate([a, (a * np.float32(1e-3) + x).astype(np.float32), (x * x).astype(np.float32)], axis=1)


def test_aggregation_bits_ignore_order_batch_and_workers():
    img = np.random.default_rng(3).standard_normal((1, 96, 80)).astype(np.float32)
    plan = PatchPlan.make((96, 80), (32, 32), 0.5)
    ref = infer(img, _fake_model, plan, 3)
    n = len(plan.patches())
    rng = np.random.default_rng(4)
    for batch, workers in ((1, 1), (2, 1), (5, 4), (n, 1), (3, 8)):
        order = list(rng.permutation(n))
        got = infer(img, _fake_model, plan, 3, batch=batch, workers=workers, order=order)
        assert np.array_equal(got.view(np.int32), ref.view(np.int32)), (batch, workers)
    # close to the float64 weighted mean
    acc = np.zeros((3, 96, 80))
    ws = np.zeros((96, 80))
    w = plan.weight().astype(np.float64)
    for _, st in plan.patches():
        sl = tuple(slice(s, s + p) for s, p in zip(st, plan.patch))
        acc[(slice(None),) + sl] += _fake_model(img[None][(slice(None), slice(None)) + sl])[0].astype(np.float64) * w
        ws[sl] += w
    assert np.abs(ref - acc / ws).max() < 1e-6


def test_the_usual_running_accumulator_changes_with_order():
    """What the order free aggregation replaces: a float16 (and a float32) running sum in finish order
    gives other bits for another order of the same patches."""
    img = np.random.default_rng(3).standard_normal((1, 96, 80)).astype(np.float32)
    plan = PatchPlan.make((96, 80), (32, 32), 0.5)
    outs = [(idx, st, _fake_model(img[None][(slice(None), slice(None)) + tuple(slice(s, s + p) for s, p in
                                                                                    zip(st, plan.patch))])[0])
            for idx, st in plan.patches()]
    for dt in (np.float16, np.float32):
        a = running_sum(plan, outs, 3, dt)
        b = running_sum(plan, outs[::-1], 3, dt)
        assert not np.array_equal(a.view(np.int32), b.view(np.int32)), dt


def test_bad_patch_settings_are_refused():
    with pytest.raises(PrepError):
        PatchPlan.make((10, 10), (16, 16))
    with pytest.raises(PrepError):
        PatchPlan.make((10, 10), (4, 4), overlap=1.0)
    plan = PatchPlan.make((8, 8), (4, 4))
    with pytest.raises(PrepError):
        infer(np.zeros((1, 8, 8), np.float32), _fake_model, plan, 3, order=[0, 0, 1])


# ----------------------------------------------------------------------------- postprocess


def test_label_tie_rule_and_nonfinite_refusal():
    s = np.float32([[1, 2, 3, 3], [1, 5, 3, 0], [1, 5, 3, 3]]).reshape(3, 1, 4)
    assert label(s).tolist() == [[0, 1, 0, 0]]
    s[1, 0, 0] = np.nan
    with pytest.raises(NonFiniteScoreError) as e:
        label(s)
    assert ts_code_of(e.value) == "TS2293"


def test_regions_are_numbered_in_row_major_order():
    m = np.array([[0, 1, 1, 0, 1],
                  [0, 0, 1, 0, 1],
                  [1, 0, 0, 0, 1],
                  [1, 1, 0, 1, 0]], bool)
    r = regions(m)
    assert r.tolist() == [[0, 1, 1, 0, 2], [0, 0, 1, 0, 2], [3, 0, 0, 0, 2], [3, 3, 0, 4, 0]]
    m3 = np.zeros((3, 3, 3), bool)
    m3[0, 0, 0] = m3[1, 0, 0] = m3[2, 2, 2] = True
    assert regions(m3)[2, 2, 2] == 2 and regions(m3)[1, 0, 0] == 1


def test_suppression_output_does_not_depend_on_input_order():
    rng = np.random.default_rng(6)
    dets = []
    for i in range(60):
        lo = tuple(int(v) for v in rng.integers(0, 40, 2))
        hi = tuple(a + int(v) for a, v in zip(lo, rng.integers(1, 20, 2)))
        dets.append(Box(lo, hi, int(rng.integers(1, 3)), float(np.float32(rng.choice([0.5, 0.75, 0.9]))),
                        int(rng.integers(1, 5))))
    dets += dets[:10]                                   # exact duplicates
    ref = suppress(dets, 0.3)
    for k in range(20):
        perm = np.random.default_rng(100 + k).permutation(len(dets))
        assert suppress([dets[i] for i in perm], 0.3) == ref


def test_suppression_threshold_is_exact():
    a = Box((0, 0), (3, 1), 1, 0.9, 3)
    b = Box((1, 0), (4, 1), 1, 0.8, 3)           # IoU 2/4 exactly
    assert len(suppress([a, b], 0.5)) == 2        # not above
    assert len(suppress([a, b], 0.4999)) == 1     # above
    c = Box((1, 0), (3, 1), 1, 0.8, 2)            # IoU 2/3 against a; the float 2/3 is below 2/3
    assert len(suppress([a, c], 2 / 3)) == 1
    with pytest.raises(NonFiniteScoreError):
        suppress([Box((0, 0), (1, 1), 1, float("nan"), 1)])


# ----------------------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def path():
    return SegmentationPath(patch=(32, 32))


def _set_threads(n):
    import numba

    numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
    torch.set_num_threads(n)


@pytest.mark.parametrize("src", [CT, MR])
def test_end_to_end_same_bits_across_threads_batches_workers_and_runs(path, src):
    """The whole path, from the DICOM bytes to the kept boxes: one digest for every numba and torch
    thread count, patch batch size, worker count, patch order and run."""
    import numba

    old = (numba.get_num_threads(), torch.get_num_threads())
    try:
        _set_threads(1)
        path.batch, path.workers = 1, 1
        ref = path.run(src)
        assert _sha(ref.stored) == GOLD[src][0] and _sha(ref.image) == GOLD[src][1]
        assert len(ref.boxes) > 0 and len(np.unique(ref.labels)) > 1
        n = len(PatchPlan.make(ref.image.shape[1:], path.patch, path.overlap).patches())
        rng = np.random.default_rng(7)
        seen = set()
        for threads, batch, workers in ((1, 1, 1), (2, 4, 1), (4, 1, 3), (3, n, 2), (4, 2, 4)):
            _set_threads(threads)
            path.batch, path.workers = batch, workers
            for run in range(2):
                r = path.run(src, order=list(rng.permutation(n)))
                seen.add(r.digests["all"])
                assert r.digests == ref.digests, (threads, batch, workers, run)
        assert seen == {ref.digests["all"]}
    finally:
        numba.set_num_threads(old[0])
        torch.set_num_threads(old[1])
        path.batch, path.workers = 1, 1


def test_stage_digests_name_the_stage_that_moved(path):
    a = path.run(CT)
    d = dicom.read(CT)
    d.stored = d.stored.copy()
    d.stored[0, 5, 5] += 1
    b = path.run(d)
    assert a.digests["decode"] != b.digests["decode"] and a.digests["preprocess"] != b.digests["preprocess"]
