"""truestar.data: integer fields scaled where the batch lands (``device_scale``), process workers that
start the next epoch early, and page locked shared memory slots copied to the device directly.

Every path must give the bits of the plain float32 path: a dataset that multiplies its uint8 images
by ``np.float32(1 / 255)`` itself, iterated with no workers on the CPU."""

import hashlib
from multiprocessing import shared_memory

import numpy as np
import pytest
import torch

from truestar.data import ArraySource, DataError, Loader, RandomCropFlip
from truestar.data import shm as S

CUDA = torch.cuda.is_available()
S255 = np.float32(1 / 255)


def _digest(batches):
    h = hashlib.sha256()
    n = 0
    for b in batches:
        for t in (b if isinstance(b, tuple) else (b,)):
            t = t.cpu() if isinstance(t, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(t))
            h.update(str(t.dtype).encode() + str(tuple(t.shape)).encode())
            h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
        n += 1
    return h.hexdigest(), n


def _u8(n=131, hw=6):
    g = np.random.default_rng(11)
    x = g.integers(0, 256, (n, 3, hw, hw), dtype=np.uint8)
    x[0] = np.arange(3 * hw * hw, dtype=np.int64).reshape(3, hw, hw) % 256     # low values
    x[1] = 255 - x[0]                                                          # high values
    return x, np.arange(n, dtype=np.int64) % 10


class FloatImages:
    """The CPU path a user writes today: the sample is scaled to float32 in the worker."""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return np.multiply(self.x[i], S255, dtype=np.float32), int(self.y[i])


class U8Images(FloatImages):
    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


class DictU8(FloatImages):
    def __getitem__(self, i):
        return {"img": self.x[i], "label": int(self.y[i])}


# ----------------------------------------------------------------------------- the conversion itself


@pytest.mark.parametrize("scale", [1 / 255, 1 / 127.5, 0.0078125, 3.7e-3, -2.5])
def test_host_scale_is_numpys_float32_product_for_every_value(scale):
    s = np.float32(scale)
    ld = Loader(ArraySource(np.arange(256, dtype=np.uint8).reshape(256, 1)), 256, shuffle=False,
                device_scale={None: scale}, as_torch=False)
    (got,) = list(ld)
    want = np.arange(256, dtype=np.uint8).astype(np.float32).reshape(256, 1) * s
    assert got.dtype == np.float32 and got.tobytes() == want.tobytes()


def test_scaled_batches_equal_the_float_dataset_for_every_worker_setting():
    x, y = _u8()
    want = _digest(Loader(FloatImages(x, y), 16, seed=3).batches(0))
    for kw in ({}, {"workers": 2}, {"workers": 2, "mode": "process"},
               {"workers": 3, "mode": "process", "prefetch": 1, "shared_memory": False}):
        with Loader(U8Images(x, y), 16, seed=3, device_scale={0: 1 / 255}, **kw) as ld:
            got = _digest(ld.batches(0))
        assert got == want, kw


def test_dict_batches_scale_by_key():
    x, y = _u8(40)
    ld = Loader(DictU8(x, y), 8, seed=1, device_scale={"img": 1 / 255})
    ref = list(Loader(FloatImages(x, y), 8, seed=1))
    for b, r in zip(ld, ref):
        assert b["img"].dtype == torch.float32 and torch.equal(b["img"], r[0]) and torch.equal(b["label"], r[1])


def test_bad_device_scale_settings_are_refused():
    x, y = _u8(10)
    for bad in ({}, [1 / 255], {0: float("inf")}, {0: float("nan")}, {0: 1e39}, {0: "a"}, {True: 1.0},
                {None: 1.0, 0: 1.0}, {1.5: 1.0}):
        with pytest.raises(DataError) as e:
            Loader(U8Images(x, y), 4, device_scale=bad)
        assert e.value.code == "TS1380", bad
    with pytest.raises(DataError) as e:
        Loader(U8Images(x, y), 4, device_scale={0: 1.0}, device="cuda", as_torch=False)
    assert e.value.code == "TS1380"


def test_a_field_that_cannot_be_scaled_is_named():
    x, y = _u8(10)
    for scale, src in (({0: 1.0}, FloatImages(x, y)),                 # float32 field
                       ({2: 1.0}, U8Images(x, y)),                    # no such position
                       ({0: 1.0}, ArraySource(x.astype(np.int32))),   # a bare array, not a tuple
                       ({1: 1.0}, U8Images(x, y))):                   # int64 labels
        with pytest.raises(DataError) as e:
            list(Loader(src, 4, device_scale=scale))
        assert e.value.code == "TS1385", scale


# ----------------------------------------------------------------------------- the layout change (device_permute)


class HwcU8Images(FloatImages):
    """The workers ship [H, W, C] uint8 (no transpose in the worker)."""

    def __getitem__(self, i):
        return np.ascontiguousarray(self.x[i].transpose(1, 2, 0)), int(self.y[i])


def test_permuted_batches_equal_the_float_dataset_for_every_worker_setting():
    x, y = _u8()
    want = _digest(Loader(FloatImages(x, y), 16, seed=3).batches(0))
    for kw in ({}, {"workers": 2}, {"workers": 2, "mode": "process"},
               {"workers": 3, "mode": "process", "prefetch": 1, "shared_memory": False}):
        with Loader(HwcU8Images(x, y), 16, seed=3, device_scale={0: 1 / 255}, device_permute={0: (0, 3, 1, 2)},
                    **kw) as ld:
            got = _digest(ld.batches(0))
        assert got == want, kw
    np_batches = list(Loader(HwcU8Images(x, y), 16, seed=3, device_permute={0: (0, 3, 1, 2)}, as_torch=False))
    ref = list(Loader(U8Images(x, y), 16, seed=3, as_torch=False))
    assert all(a[0].flags.c_contiguous and np.array_equal(a[0], b[0]) for a, b in zip(np_batches, ref))


def test_bad_device_permute_settings_are_refused():
    x, y = _u8(10)
    for bad in ({}, [(0, 1)], {0: (0, 0, 1)}, {0: (1, 2)}, {0: (0,)}, {0: "ab"}, {0: (0, True)}, {True: (1, 0)},
                {None: (1, 0), 0: (1, 0)}, {0: 3}):
        with pytest.raises(DataError) as e:
            Loader(U8Images(x, y), 4, device_permute=bad)
        assert e.value.code == "TS1380", bad
    with pytest.raises(DataError) as e:
        Loader(U8Images(x, y), 4, device_permute={0: (0, 1, 2, 3)}, device="cuda", as_torch=False)
    assert e.value.code == "TS1380"
    with pytest.raises(DataError) as e:     # whole batch and fields mixed across the two settings
        Loader(U8Images(x, y), 4, device_scale={None: 1.0}, device_permute={0: (0, 1, 2, 3)})
    assert e.value.code == "TS1380"
    for perm, src in (({0: (0, 2, 1)}, U8Images(x, y)), ({3: (0, 1, 2, 3)}, U8Images(x, y))):
        with pytest.raises(DataError) as e:
            list(Loader(src, 4, device_permute=perm))
        assert e.value.code == "TS1385", perm


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_device_permute_and_scale_are_one_pass_with_the_cpu_bits():
    x, y = _u8(203, 8)
    ref = Loader(FloatImages(x, y), 16, seed=7)
    want = [_digest(ref.batches(e)) for e in range(3)]
    for kw in ({"device_scale": {0: 1 / 255}, "device_permute": {0: (0, 3, 1, 2)}},):
        with Loader(HwcU8Images(x, y), 16, seed=7, workers=2, mode="process", pin_memory=True, device="cuda",
                    **kw) as ld:
            got = []
            for _ in range(3):
                bs = list(ld)
                assert all(b[0].is_cuda and b[0].is_contiguous() and b[0].dtype == torch.float32 for b in bs)
                got.append(_digest(bs))
        assert got == want
    # permute only: the uint8 batch in the CHW order
    ref8 = Loader(U8Images(x, y), 16, seed=7)
    with Loader(HwcU8Images(x, y), 16, seed=7, device="cuda", device_permute={0: (0, 3, 1, 2)}) as ld:
        assert _digest(ld.batches(0)) == _digest(ref8.batches(0))


# ----------------------------------------------------------------------------- next epoch started early


def test_next_epoch_jobs_are_used_and_give_the_same_bits():
    x, y = _u8(203)
    src = ArraySource(x, y)
    ref = Loader(src, 16, seed=7, transform=RandomCropFlip(2))
    want = [_digest(ref.batches(e)) for e in range(3)]
    with Loader(src, 16, seed=7, transform=RandomCropFlip(2), workers=2, mode="process") as ld:
        got = []
        for e in range(3):
            got.append(_digest(ld))
            assert ld._carry is not None and ld._carry[0][0] == e + 1     # the next epoch's jobs wait
            assert len(ld._carry[1]) == ld.workers * ld.prefetch
        assert got == want


def test_jobs_started_for_another_position_are_dropped():
    x, y = _u8(203)
    src = ArraySource(x, y)
    ref = Loader(src, 16, seed=7, transform=RandomCropFlip(2))
    with Loader(src, 16, seed=7, transform=RandomCropFlip(2), workers=2, mode="process") as ld:
        list(ld)                                     # leaves epoch 1's first jobs
        ld.set_epoch(4)
        assert _digest(ld) == _digest(ref.batches(4))
        state = ld.state_dict()                      # epoch 5, position 0, jobs of epoch 5 waiting
        it = iter(ld)
        part = [next(it) for _ in range(3)]
        it.close()                                   # break: the in flight jobs are dropped
        assert ld._carry is None
        ld.load_state_dict(state)
        assert _digest(ld) == _digest(ref.batches(5))
        assert _digest(part) == _digest(list(ref.batches(5))[:3])
        assert _digest(ld.batches(2)) == _digest(ref.batches(2))     # another epoch, position restored
        assert ld.epoch == 6


def test_no_segment_left_after_close_with_next_epoch_jobs_waiting():
    x, y = _u8(203)
    ld = Loader(ArraySource(x, y), 16, seed=7, transform=RandomCropFlip(2), workers=2, mode="process")
    list(ld)
    assert ld._carry is not None
    names = ld._ring.names()
    assert names
    ld.close()
    assert ld._carry is None
    for n in names:
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(n)


def test_threads_do_not_start_the_next_epoch():
    x, y = _u8(64)
    with Loader(ArraySource(x, y), 16, seed=7, workers=2) as ld:
        list(ld)
        assert ld._carry is None


# ----------------------------------------------------------------------------- page locked slots (fake locker)


def test_ring_locks_every_new_slot_once_and_unlocks_before_unmapping():
    locked, unlocked = [], []

    def lock(addr, size):
        locked.append((addr, size))
        return len(locked) != 2               # the second slot is refused: it stays ordinary memory

    ring = S.Ring(keep=2)
    ring.lock_pages(lock, unlocked.append)
    ring.grow(1000)
    a, b, c = ring.acquire(), ring.acquire(), ring.acquire()
    assert [s.locked for s in (a, b, c)] == [True, False, True] and len(locked) == 3
    ring.release(a)
    assert ring.acquire() is a and len(locked) == 3       # reused, not locked again
    held = ring.view(c, ("a", 0, "|u1", (10,)))           # a batch still maps c
    for s in (a, b):
        ring.release(s)
    ring.close()
    assert sorted(unlocked) == [locked[0][0]]             # a unlocked; c waits for its batch
    del held
    import gc
    gc.collect()
    assert sorted(unlocked) == sorted([locked[0][0], locked[2][0]])


def test_a_locker_that_raises_leaves_the_slot_usable():
    def lock(addr, size):
        raise RuntimeError("no driver")

    ring = S.Ring(keep=2)
    ring.lock_pages(lock, lambda a: None)
    ring.grow(64)
    s = ring.acquire()
    assert s is not None and not s.locked
    ring.close()


# ----------------------------------------------------------------------------- on the GPU


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("dtype", ["uint8", "int8", "int16"])
def test_device_scale_is_bit_equal_to_numpy_for_every_value(dtype):
    info = np.iinfo(dtype)
    vals = np.arange(info.min, info.max + 1, dtype=np.int64).astype(dtype)
    for scale in (1 / 255, 1 / 127.5, 0.0078125, 3.7e-3, -2.5, 1 / 32767):
        want = np.multiply(vals, np.float32(scale), dtype=np.float32)
        ld = Loader(ArraySource(vals.reshape(-1, 1)), len(vals), shuffle=False, device="cuda",
                    device_scale={None: scale})
        (got,) = list(ld)
        assert got.is_cuda and got.dtype == torch.float32
        assert got.cpu().numpy().reshape(-1).tobytes() == want.tobytes(), (dtype, scale)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_process_workers_copy_from_locked_slots_with_the_cpu_bits():
    x, y = _u8(203, 8)
    ref = Loader(FloatImages(x, y), 16, seed=7)
    want = [_digest(ref.batches(e)) for e in range(3)]
    for scaled in (False, True):
        src = U8Images(x, y) if scaled else FloatImages(x, y)
        kw = {"device_scale": {0: 1 / 255}} if scaled else {}
        with Loader(src, 16, seed=7, workers=2, mode="process", pin_memory=True, device="cuda", **kw) as ld:
            got = [_digest(ld) for _ in range(3)]
            assert ld._ring.created and all(s.locked for s in ld._ring.slots.values())
        assert got == want, scaled


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_a_slot_is_not_written_again_before_its_device_copy_ran():
    # a long kernel in front of the copies: if a slot went back to the ring when the CPU views were
    # dropped (before the copy ran), the workers would write later batches into it first
    x, y = _u8(512, 16)
    with Loader(U8Images(x, y), 8, seed=2, workers=2, mode="process", prefetch=2, pin_memory=True, device="cuda",
                device_scale={0: 1 / 255}) as ld:
        list(ld)                                     # sizes the slots; every later slot is locked
        for e in range(1, 3):
            torch.cuda._sleep(int(5e8))
            got = list(ld)
            torch.cuda.synchronize()
            want = list(Loader(FloatImages(x, y), 8, seed=2).batches(e))
            assert all(torch.equal(a[0].cpu(), b[0]) and torch.equal(a[1].cpu(), b[1]) for a, b in zip(got, want))


# ----------------------------------------------------------------------------- whole batch reads built in the slot


@pytest.mark.parametrize("transform", [None, RandomCropFlip(2)])
def test_whole_batch_reads_and_batch_transforms_build_in_the_slot(transform):
    from truestar.data.loader import _Job

    x, y = _u8(64, 8)
    src = ArraySource(x, y)
    job = _Job(src, transform, None, 7)
    assert job.batched
    idx = np.array([5, 3, 60, 0, 17, 9], dtype=np.int64)
    want = job(2, 0, idx)                                      # outside a worker: ordinary memory
    ring = S.Ring(keep=2)
    try:
        ring.grow(S.plan(want)[1])
        s = ring.acquire()
        with S.filling(s.name, s.size, 2):
            got = job(2, 0, idx)
        _, _, leaves = S.plan(got)
        base = np.frombuffer(S._ATTACHED[s.name].buf, np.uint8).__array_interface__["data"][0]
        placed = [a.__array_interface__["data"][0] == base + off for off, a in leaves]
        # the images always; the labels too when there is no transform (a transform keeps them as read)
        assert placed == ([True, True] if transform is None else [True, False])
        before = s.base.copy()
        out = S.put(got, s.name, s.size, 2)
        if transform is None:
            assert np.array_equal(s.base, before)              # nothing rewritten
        mapped = ring.view(s, out[1])
        assert all(u.dtype == v.dtype and u.tobytes() == v.tobytes() for u, v in zip(mapped, want))
        del mapped
    finally:
        ring.close()


def test_whole_batch_reads_keep_the_bits_and_the_index_errors():
    x, y = _u8(30, 4)
    src = ArraySource(x, y)
    idx = np.array([29, -1, 0, -30, 7], dtype=np.int64)
    got = src.get_batch(idx)
    assert all(np.array_equal(g, a[idx]) and g.flags.c_contiguous for g, a in zip(got, (x, y)))
    for bad in (np.array([30]), np.array([-31])):
        with pytest.raises(IndexError):
            src.get_batch(bad)
    empty = src.get_batch(np.array([], dtype=np.int64))
    assert empty[0].shape == (0, 3, 4, 4)
