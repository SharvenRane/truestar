"""truestar.data process workers with shared memory batch transfer: the same bits as every other mode,
batches the caller keeps are never overwritten, and no segment outlives the loader, a dead worker or
the interpreter."""

import gc
import hashlib
import os
import subprocess
import sys
from multiprocessing import shared_memory

import numpy as np
import pytest
import torch

from truestar.data import ArraySource, DataError, Loader, RandomCropFlip


def _digest(batches):
    h = hashlib.sha256()
    for b in batches:
        for t in (b if isinstance(b, tuple) else (b,)):
            h.update(str(t.dtype).encode() + str(tuple(t.shape)).encode())
            h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _images(n=203):
    g = np.random.default_rng(5)
    return g.standard_normal((n, 3, 8, 8)).astype(np.float32), np.arange(n, dtype=np.int64) % 10


def _gone(name):
    try:
        s = shared_memory.SharedMemory(name)
    except FileNotFoundError:
        return True
    s.close()
    return False


class DictCollate:
    def __call__(self, samples):
        return {"x": np.stack([s[0] for s in samples]), "y": np.array([s[1] for s in samples], np.int16),
                "n": np.int64(len(samples))}


class Tagged:
    """A transform giving batches with a list of strings: not shareable, so they are pickled."""

    def __call__(self, sample, key):
        return sample[0], f"k{key}"


class CrashOnce:
    """Kills its worker process the first time it runs while ``marker`` does not exist."""

    def __init__(self, marker):
        self.marker = marker

    def __call__(self, sample, key):
        if not os.path.exists(self.marker):
            open(self.marker, "w").close()
            os._exit(3)
        return sample


def _loader(src, **kw):
    kw.setdefault("transform", RandomCropFlip(2))
    return Loader(src, 16, seed=7, workers=kw.pop("workers", 2), mode="process", **kw)


@pytest.mark.slow
def test_shared_memory_batches_are_the_bits_of_every_other_mode():
    x, y = _images()
    src = ArraySource(x, y)
    want = _digest(Loader(src, 16, seed=7, transform=RandomCropFlip(2)))
    for kw in ({"workers": 2}, {"workers": 3, "prefetch": 1}, {"workers": 2, "shared_memory": False}):
        with _loader(src, **kw) as ld:
            assert _digest(ld) == want and _digest(ld.batches(0)) == want
            if kw.get("shared_memory", True):
                assert ld._ring.created > 0 and ld._ring.size > 0
            else:
                assert ld._ring is None
    # dict batches with a scalar field and the last, shorter batch
    with _loader(src, transform=None, collate=DictCollate()) as ld, \
            Loader(src, 16, seed=7, collate=DictCollate()) as ref:
        got, exp = list(ld.batches(1)), list(ref.batches(1))
        assert len(got) == len(exp) == 13
        for g, e in zip(got, exp):
            assert list(g) == ["x", "y", "n"]
            for k in g:
                assert g[k].dtype == e[k].dtype and torch.equal(g[k], e[k])
    # batches with non numeric fields are pickled
    with _loader(src, transform=Tagged()) as ld:
        b = next(iter(ld))
        assert isinstance(b[1], list) and b[1][0].startswith("k") and ld._ring.size == 0


def test_kept_batches_are_never_overwritten():
    x, y = _images()
    src = ArraySource(x, y)
    ref = Loader(src, 16, seed=7, transform=RandomCropFlip(2))
    with _loader(src, prefetch=1) as ld:
        e0 = [tuple(t.clone() for t in b) for b in ref.batches(0)]
        held = list(ld)                      # every batch of the epoch alive at once: the ring grows
        first = next(iter(ld))               # epoch 1, batch 0, kept across two more epochs
        first_copy = tuple(t.clone() for t in first)
        for _ in range(2):
            for _b in ld:
                pass
        assert all(torch.equal(a, b) for h, e in zip(held, e0) for a, b in zip(h, e))
        assert all(torch.equal(a, b) for a, b in zip(first, first_copy))
        assert ld._ring.created <= len(e0) + 2 * 2 + 4 + 2


def test_break_mid_epoch_and_exact_resume():
    x, y = _images()
    src = ArraySource(x, y)
    full = _digest(Loader(src, 16, seed=7, transform=RandomCropFlip(2)).batches(0))
    with _loader(src) as ld:
        it = iter(ld)
        part = [next(it) for _ in range(5)]
        state = ld.state_dict()
        it.close()                           # jobs still in flight finish into their own slots
    with _loader(src, workers=3) as ld2:
        ld2.load_state_dict(state)
        rest = list(ld2)
    assert _digest(part + rest) == full


def test_no_segment_left_after_close_or_a_dead_worker(tmp_path):
    x, y = _images()
    src = ArraySource(x, y)
    ld = _loader(src)
    for _b in ld:
        pass
    _b = None
    names = ld._ring.names()
    assert names
    gc.collect()
    ld.close()
    assert all(_gone(n) for n in names)

    ld = _loader(src, transform=CrashOnce(str(tmp_path / "crashed")))
    with pytest.raises(DataError) as e:
        list(ld)
    assert e.value.code == "TS1384" and "died" in str(e.value)
    assert ld._pool is None and ld._ring is None
    # only one worker dies (the first to make the marker); the other can hand over batch 0 before the
    # broken pool is seen, and the loader then resumes after it (exact resume). So the reference is the
    # epoch from the position the failed iteration reached, not always from batch 0 (CI ubuntu 3.10 slice 6,
    # 2026-12-08: the full epoch digest against a resumed iteration).
    skip = ld.position // 16
    want = _digest(list(Loader(src, 16, seed=7).batches(ld.epoch))[skip:])
    assert _digest(ld) == want               # the next iteration starts new workers
    names = ld._ring.names()
    ld.close()
    assert all(_gone(n) for n in names)


def test_no_segment_left_at_interpreter_exit(tmp_path):
    script = tmp_path / "leave_open.py"
    script.write_text(
        "import sys\n"
        "import numpy as np\n"
        "from truestar.data import Loader\n"
        "if __name__ == '__main__':\n"
        "    ld = Loader(np.zeros((64, 1000), np.float32), 8, workers=2, mode='process')\n"
        "    it = iter(ld)\n"
        "    kept = [next(it) for _ in range(4)]\n"
        "    print(' '.join(ld._ring.names()))\n"
        "    sys.stdout.flush()\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(os.path.dirname(__file__), "..", "src"),
                                         env.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, env=env)
    assert out.returncode == 0, out.stderr
    names = out.stdout.split()
    assert names and all(_gone(n) for n in names)
    assert "leaked" not in out.stderr


def test_default_collate_builds_the_batch_in_the_slot_and_put_copies_nothing():
    from truestar.data import collate
    from truestar.data import shm
    C = sys.modules["truestar.data.collate"]               # the module (the package exports the function)

    samples = [{"img": np.full((3, 8, 8), k, np.float32), "lab": (k, k / 3, k % 2 == 0)} for k in range(9)]
    want = collate(samples)
    ring = shm.Ring(keep=2)
    try:
        ring.grow(shm.plan(want)[1])
        s = ring.acquire()
        with shm.filling(s.name, s.size, 2):
            got = collate(samples)
        assert C._ALLOC is None                                   # only inside the block
        _, _, leaves = shm.plan(got)
        # the worker's own mapping of the slot (here the same process maps it a second time)
        base = np.frombuffer(shm._ATTACHED[s.name].buf, np.uint8).__array_interface__["data"][0]
        for off, a in leaves:                                     # every leaf at its planned place
            assert a.__array_interface__["data"][0] == base + off
        s.base[:] = 0
        with shm.filling(s.name, s.size, 2):
            got = collate(samples)
        before = s.base.copy()
        out = shm.put(got, s.name, s.size, 2)
        assert out[0] == "shm" and np.array_equal(s.base, before)  # nothing rewritten
        mapped = ring.view(s, out[1])
        assert np.array_equal(mapped["img"], want["img"])
        for u, v in zip(mapped["lab"], want["lab"]):
            assert u.dtype == v.dtype and u.tobytes() == v.tobytes()
        del mapped
    finally:
        ring.close()


def test_put_is_right_when_slot_arrays_sit_at_other_offsets():
    # a custom collate may reorder arrays built in the slot: put must not overwrite one with another
    from truestar.data import collate, shm

    samples = [(np.full(4000, k, np.float64), np.full(3000, -k, np.float64)) for k in range(5)]
    ring = shm.Ring(keep=2)
    try:
        ref = collate(samples)
        ring.grow(shm.plan(ref)[1])
        s = ring.acquire()
        with shm.filling(s.name, s.size, 2):
            a, b = collate(samples)
        out = shm.put((b, a), s.name, s.size, 2)                 # swapped: b planned at a's offset
        mapped = ring.view(s, out[1])
        assert np.array_equal(mapped[0], ref[1]) and np.array_equal(mapped[1], ref[0])
        del mapped, a, b
    finally:
        ring.close()


def test_slots_too_small_for_a_batch_fall_back_to_ordinary_memory():
    from truestar.data import collate, shm

    samples = [np.full(100, k, np.int32) for k in range(8)]
    ring = shm.Ring(keep=2)
    try:
        ring.grow(1)
        s = ring.acquire()
        with shm.filling(s.name, 64, 2):                          # 64 bytes: the 3200 byte leaf does not fit
            got = collate(samples)
        assert np.array_equal(got, np.stack(samples))
        assert shm.put(got, s.name, 64, 2)[0] == "obj"
        ring.release(s)
    finally:
        ring.close()


class _BrokenPool:
    """An executor whose workers already died: ``submit`` raises, as a real broken pool does."""

    def submit(self, *a, **k):
        import concurrent.futures.process as cfp

        raise cfp.BrokenProcessPool("a child process terminated abruptly")

    def shutdown(self, *a, **k):
        pass


@pytest.mark.parametrize("shared", [False, True])
def test_a_pool_broken_before_submit_is_reported_and_restarted(shared):
    # a worker that dies may break the pool before the loader asks for its result: submit raises then
    from truestar.data import shm

    x, y = _images()
    ld = _loader(ArraySource(x, y), shared_memory=shared)
    ld._pool = _BrokenPool()
    if shared:
        ld._ring = shm.Ring(keep=4)
        ld._ring_closer = ld._ring.close
    with pytest.raises(DataError) as e:
        list(ld)
    assert e.value.code == "TS1384" and "died" in str(e.value)
    assert ld._pool is None and ld._ring is None
    assert _digest(ld) == _digest(Loader(ArraySource(x, y), 16, seed=7, transform=RandomCropFlip(2)))
    ld.close()
