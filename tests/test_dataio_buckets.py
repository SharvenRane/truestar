"""Bucketed multi resolution loading (truestar.data.BucketLoader, docs/DATA.md "Buckets"): one bucket
per batch, equal step counts on every rank, the order a pure function of (seed, epoch, rank, world)
whatever the workers, and exact mid epoch resume."""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from truestar.data import BucketLoader, DataError, Loader, bucket_plan

SHAPES = [(3, 8, 8), (3, 8, 16), (3, 16, 8), (2, 4, 4, 4)]       # three image resolutions and a video clip


class Frames:
    """Item i: an array of its bucket's shape filled with i (picklable for process workers)."""

    def __init__(self, n=103):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return np.full(SHAPES[self.key(i)], float(i), dtype=np.float32), np.int64(i)

    @staticmethod
    def key(i):
        return (i * 7 + i // 5) % len(SHAPES)

    def fingerprint(self):
        return f"frames{self.n}"


KEYS = [SHAPES[Frames.key(i)] for i in range(103)]
SIZES = {SHAPES[0]: 4, SHAPES[1]: 2, SHAPES[2]: 2, SHAPES[3]: 3}


def make(rank=0, world=2, seed=5, **kw):
    return BucketLoader(Frames(), SIZES, KEYS, seed=seed, rank=rank, world=world, **kw)


def digest(batches):
    h = hashlib.sha256()
    for x, i in batches:
        h.update(np.asarray(x).tobytes())
        h.update(np.asarray(i).tobytes())
    return h.hexdigest()


def test_every_batch_is_one_bucket_and_ranks_take_equal_steps_without_overlap():
    world = 3
    loaders = [make(r, world) for r in range(world)]
    n = len(loaders[0])
    assert all(len(L) == n for L in loaders) and n > 0
    epochs = [list(L) for L in loaders]
    assert all(len(e) == n for e in epochs)
    keys = loaders[0].batch_keys(0)
    seen = []
    for r, ep in enumerate(epochs):
        for (x, idx), k in zip(ep, keys):
            assert tuple(x.shape[1:]) == k and len(idx) == SIZES[k]          # step k is bucket k on every rank
            assert all(KEYS[int(i)] == k for i in idx)
            seen.extend(int(i) for i in idx)
    assert len(seen) == len(set(seen)) == loaders[0].epoch_size == 103 - loaders[0].dropped()
    for b, k in enumerate(loaders[0].keys):     # what is left out of a bucket is less than one global batch
        members = sum(1 for kk in KEYS if kk == k)
        assert members - sum(1 for i in seen if KEYS[i] == k) < world * SIZES[k]
    assert len(set(keys)) == len(SHAPES)          # batches of every bucket, interleaved
    assert keys != sorted(keys, key=loaders[0].keys.index)


def test_order_is_a_pure_function_of_seed_epoch_rank_world_whatever_the_workers():
    base = digest(make(1, 2))
    assert digest(make(1, 2, workers=2)) == base
    assert digest(make(1, 2, workers=2, mode="process")) == base
    assert digest(make(1, 2, workers=2, mode="process", shared_memory=False)) == base
    other = [digest(make(1, 2, seed=6)), digest(make(0, 2)), digest(make(1, 3))]
    assert len({base, *other}) == 4
    L = make(1, 2)
    e0, e1 = digest(L), digest(L)                 # epochs 0 and 1 differ, and epoch 1 is a function of 1
    assert e0 == base and e1 != e0 and digest(make(1, 2).batches(1)) == e1
    assert make(1, 2).batch_keys(0) != make(1, 2).batch_keys(1)


def test_order_is_the_same_in_another_process_with_another_hash_seed():
    code = ("import sys, json; sys.path.insert(0, 'tests'); import test_dataio_buckets as T;"
            "print(json.dumps([T.digest(T.make(1, 2)), [list(k) for k in T.make(1, 2).batch_keys(3)]]))")
    env = dict(os.environ, PYTHONHASHSEED="12345")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    d, keys = json.loads(out.stdout.strip().splitlines()[-1])
    assert d == digest(make(1, 2)) and [tuple(k) for k in keys] == make(1, 2).batch_keys(3)


def test_plan_is_pinned():
    """The definition of the plan (docs/DATA.md "Buckets") pinned: a change to the keyed order, the
    bucket numbering or the cut into global batches changes these."""
    p = bucket_plan(np.array([0, 1, 0, 0, 1, 0, 1, 1, 0, 0]), [2, 1], seed=1, epoch=0, world=2)
    assert [(b, idx.tolist()) for b, idx in p] == PINNED


PINNED = None  # filled below from the definition written out by hand


def _by_hand():
    from truestar import rng
    ids = [0, 1, 0, 0, 1, 0, 1, 1, 0, 0]
    out = []
    for b, size in enumerate([2, 1]):
        m = [i for i, x in enumerate(ids) if x == b]
        K = rng.stream_key(1, "truestar.data/bucket", [0, b])
        m.sort(key=lambda i: (rng.mix(K ^ i), i))
        g = 2 * size
        out += [(b, m[j * g:(j + 1) * g]) for j in range(len(m) // g)]
    K = rng.stream_key(1, "truestar.data/bucket_order", [0])
    order = sorted(range(len(out)), key=lambda g: (rng.mix(K ^ g), g))
    return [out[g] for g in order]


PINNED = _by_hand()


@pytest.mark.parametrize("mode", ["serial", "process"])
def test_resume_at_every_batch_boundary_equals_the_uninterrupted_run(mode):
    kw = {"workers": 2, "mode": "process"} if mode == "process" else {}
    whole = make(0, 2, **kw)
    straight = list(whole) + list(whole)         # epochs 0 and 1
    whole.close()
    n = len(make())
    for k in (range(n + 1) if mode == "serial" else [n // 2]):
        a = make(0, 2, **kw)
        it = iter(a)
        for _ in range(k):
            next(it)
        state = json.loads(json.dumps(a.state_dict()))
        a.close()
        b = make(0, 2, **kw)
        b.load_state_dict(state)
        rest = list(b) + list(b)                 # the rest of epoch 0, then epoch 1
        b.close()
        assert len(rest) == 2 * n - k and digest(rest) == digest(straight[k:]), k


def test_refusals():
    a = make()
    s = a.state_dict()
    keys = list(KEYS)
    keys[0] = SHAPES[3]
    with pytest.raises(DataError) as e:
        BucketLoader(Frames(), SIZES, keys, seed=5, rank=0, world=2).load_state_dict(s)
    assert e.value.code == "TS1383"
    with pytest.raises(DataError) as e:
        make(seed=9).load_state_dict(s)
    assert e.value.code == "TS1382"
    with pytest.raises(DataError) as e:
        make().load_state_dict(Loader(Frames(), 4, seed=5, rank=0, world=2).state_dict())
    assert e.value.code == "TS1382"
    with pytest.raises(DataError) as e:
        make().load_state_dict(s, elastic=True)
    assert e.value.code == "TS1382"
    with pytest.raises(DataError) as e:
        BucketLoader(Frames(), {SHAPES[0]: 2}, KEYS)
    assert e.value.code == "TS1380"
    with pytest.raises(DataError) as e:
        BucketLoader(Frames(), 2, KEYS[:-1])
    assert e.value.code == "TS1380"


def test_a_key_function_and_an_int_batch_size():
    a = BucketLoader(Frames(), 2, lambda i: SHAPES[Frames.key(i)], seed=5)
    b = BucketLoader(Frames(), 2, KEYS, seed=5)
    assert digest(a) == digest(b) and a.bucket_fingerprint() == b.bucket_fingerprint()
