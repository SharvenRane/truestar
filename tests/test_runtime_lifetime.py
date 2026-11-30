"""R3-1: a host view from Tensor.numpy() keeps the memory it points at alive.

The view used to wrap a raw address with no reference to the Buffer, so dropping the Tensor
returned a pool block for reuse (or released a DLPack producer, or freed the array behind
from_numpy) while the view still pointed at it. Every check here is deterministic: it watches the
owner (pool bytes, a weakref to the producer) instead of hoping freed memory gets overwritten.
"""

import gc
import weakref

import numpy as np
import pytest

from truestar.runtime import dlpack
from truestar.runtime import tensor as T
from truestar.runtime.alloc import CachingPool
from truestar.runtime.cpu import CpuMemory


def test_numpy_view_keeps_pool_block_out_of_reuse():
    pool = CachingPool(CpuMemory(align=256), release_threshold=1 << 30)
    t = T.empty((256,), "float32", "cpu", allocator=pool)
    t.numpy()[:] = 7.0
    addr = t.data_ptr()
    view = t.numpy()
    del t
    gc.collect()
    assert pool.stats.live_bytes > 0                 # the view still owns the block
    u = T.empty((256,), "float32", "cpu", allocator=pool)
    assert u.data_ptr() != addr                      # so a new tensor cannot get it
    u.numpy()[:] = -1.0
    assert (view == 7.0).all()
    del view, u
    gc.collect()
    assert pool.stats.live_bytes == 0                # dropping the view returns the block


def test_numpy_view_of_a_strided_slice_keeps_its_buffer():
    pool = CachingPool(CpuMemory(align=256), release_threshold=1 << 30)
    t = T.empty((8, 8), "float64", "cpu", allocator=pool)
    t.numpy()[:] = np.arange(64.0).reshape(8, 8)
    view = t[2:, 1::3].numpy()
    del t
    gc.collect()
    assert pool.stats.live_bytes > 0
    assert np.array_equal(view, np.arange(64.0).reshape(8, 8)[2:, 1::3])
    del view
    gc.collect()
    assert pool.stats.live_bytes == 0


def test_numpy_view_keeps_from_numpy_source_alive():
    src = np.arange(1000, dtype=np.float32)
    w = weakref.ref(src)
    view = T.from_numpy(src).numpy()
    del src
    gc.collect()
    assert w() is not None
    assert np.array_equal(view, np.arange(1000, dtype=np.float32))
    del view
    gc.collect()
    assert w() is None


def test_numpy_view_keeps_dlpack_producer_alive():
    src = np.arange(1000, dtype=np.float64)
    w = weakref.ref(src)
    view = dlpack.from_dlpack(src).numpy()
    del src
    gc.collect()
    assert w() is not None                            # the producer was not released under the view
    assert np.array_equal(view, np.arange(1000, dtype=np.float64))
    del view
    gc.collect()
    assert w() is None


def test_numpy_view_keeps_torch_dlpack_producer_alive():
    torch = pytest.importorskip("torch")
    src = torch.arange(1000, dtype=torch.float32)
    w = weakref.ref(src)
    view = dlpack.from_dlpack(src).numpy()
    del src
    gc.collect()
    assert w() is not None
    assert np.array_equal(view, np.arange(1000, dtype=np.float32))
    del view
    gc.collect()
    assert w() is None


def test_numpy_view_of_empty_tensor():
    pool = CachingPool(CpuMemory(align=256), release_threshold=1 << 30)
    t = T.empty((0, 4), "float32", "cpu", allocator=pool)
    v = t.numpy()
    assert v.shape == (0, 4) and v.dtype == np.float32
