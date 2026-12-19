"""Phase D1: the torch free tensor runtime (docs/RUNTIME_NATIVE.md).

CPU tests run everywhere (including the no-torch CI job). CUDA tests skip without an NVIDIA
driver. The Triton acceptance test runs real Truestar kernel IR kernels in a subprocess with torch
blocked from importing and compares their bits with the same kernels on the torch executor.
"""

import gc
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from truestar.runtime import alloc, dlpack, errors
from truestar.runtime import tensor as T
from truestar.runtime.alloc import Arena, CachingPool, Request, check_plan, plan_arena
from truestar.runtime.cpu import CpuMemory

HERE = os.path.dirname(os.path.abspath(__file__))


def _cuda_ok():
    try:
        from truestar.runtime import cuda
        return cuda.is_available()
    except Exception:
        return False


CUDA = _cuda_ok()
needs_cuda = pytest.mark.skipif(not CUDA, reason="no CUDA driver or device")


def _triton_ok():
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


# ------------------------------------------------------------------------------- dtypes

def test_dtype_table_and_names():
    assert T.dtype("float32") is T.float32 and T.dtype("torch.float32") is T.float32
    assert T.dtype(np.float16) is T.float16 and T.dtype(np.dtype("int64")) is T.int64
    assert str(T.bfloat16) == "bfloat16" and T.bfloat16.host == np.uint16 and not T.bfloat16.exact_host
    assert T.float32.dl == (2, 32) and T.bfloat16.dl == (4, 16) and T.bool_.dl == (6, 8)
    assert T.from_dlpack_dtype(2, 64) is T.float64
    with pytest.raises(errors.TensorError) as e:
        T.dtype("complex64")
    assert e.value.code == "TS1593"
    with pytest.raises(errors.DLPackExchangeError):
        T.from_dlpack_dtype(2, 32, lanes=4)


def test_device_parse():
    assert T.Device("cuda:1") == T.Device("cuda", 1) and str(T.Device("cuda")) == "cuda:0"
    assert T.Device("cpu") == "cpu" and T.Device("cpu").index is None


# ------------------------------------------------------------------------------- CPU tensors

def test_cpu_views_match_numpy():
    a = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    t = T.from_numpy(a)
    assert np.shares_memory(t.numpy(), a)
    assert np.array_equal(t.permute(2, 0, 1).numpy(), a.transpose(2, 0, 1))
    assert np.array_equal(t[1, :, 1::2].numpy(), a[1, :, 1::2])
    assert np.array_equal(t[..., 3].numpy(), a[..., 3])
    assert np.array_equal(t[:, 1:2].expand(2, 5, 4).numpy(), np.broadcast_to(a[:, 1:2], (2, 5, 4)))
    assert np.array_equal(t.reshape(6, 4).numpy(), a.reshape(6, 4))
    assert t.T.shape == (4, 3, 2) and not t.T.is_contiguous() and t.is_contiguous()
    assert t[1].data_ptr() == a[1].ctypes.data


def test_refusals():
    a = np.arange(10, dtype=np.float32)
    t = T.from_numpy(a)
    with pytest.raises(errors.TensorError):
        t[::-1]
    with pytest.raises(errors.TensorError):
        T.Tensor(t.buffer, 0, (10,), (-1,), "float32")
    with pytest.raises(errors.TensorError):
        T.Tensor(t.buffer, 8, (10,), None, "float32")          # past the end of the buffer
    with pytest.raises(errors.TensorError):
        t.reshape(3, 3)
    with pytest.raises(errors.TensorError):
        T.from_numpy(a).T.copy_(T.from_numpy(a.astype(np.float64)))   # no implicit cast
    # a reversed NumPy view is copied once into a positive stride Tensor (never a negative stride)
    r = T.from_numpy(a[::-1])
    assert all(s > 0 for s in r.strides) and np.array_equal(r.numpy(), a[::-1])


def test_bit_reinterpretation_not_cast():
    bits = np.array([0x3F80, 0x4000, 0xBF80], np.uint16)      # bfloat16 1, 2, -1
    t = T.from_numpy(bits, dt="bfloat16")
    assert t.dtype is T.bfloat16 and np.array_equal(t.numpy(), bits)
    with pytest.raises(errors.TensorError):
        T.from_numpy(np.zeros(3, np.float32), dt="bfloat16")


# ------------------------------------------------------------------------------- DLPack (CPU)

@pytest.mark.parametrize("versioned", [True, False])
def test_dlpack_cpu_zero_copy_both_ways(versioned):
    a = np.arange(24, dtype=np.float32).reshape(4, 6)
    base = dlpack.live_exports()
    t = T.from_numpy(a)[1:, 2:5]                     # a view with an offset and strides
    cap = t.__dlpack__(max_version=(1, 0) if versioned else None)
    n = np.from_dlpack(_Cap(cap, t.__dlpack_device__()))
    assert n.ctypes.data == a[1:, 2:5].ctypes.data and np.array_equal(n, a[1:, 2:5])
    assert dlpack.live_exports() == base + 1
    del n, cap
    gc.collect()
    assert dlpack.live_exports() == base
    u = dlpack.from_dlpack(a[:, 1:])
    assert u.data_ptr() == a[:, 1:].ctypes.data and u.strides == (6, 1)
    assert np.array_equal(u.numpy(), a[:, 1:])
    # a capsule never consumed still runs the deleter
    cap2 = T.from_numpy(a).__dlpack__()
    assert dlpack.live_exports() == base + 1
    del cap2
    gc.collect()
    assert dlpack.live_exports() == base


def test_dlpack_roundtrip_through_ourselves_releases():
    a = np.ones((3, 3), np.float64)
    base = dlpack.live_exports()
    t = T.from_numpy(a)
    u = dlpack.from_dlpack(t)
    assert u.data_ptr() == t.data_ptr() and dlpack.live_exports() == base + 1
    u.buffer.release()
    assert dlpack.live_exports() == base


def test_dlpack_refuses_device_move():
    t = T.from_numpy(np.zeros(3, np.float32))
    with pytest.raises(BufferError):
        t.__dlpack__(dl_device=(2, 0))


class _Cap:
    """Wraps a capsule so np.from_dlpack can call __dlpack__ on it."""

    def __init__(self, cap, dev):
        self.cap, self.dev = cap, dev

    def __dlpack__(self, **_):
        return self.cap

    def __dlpack_device__(self):
        return self.dev


# ------------------------------------------------------------------------------- arena plans

def _random_requests(rs, n=40, steps=30):
    out = []
    for k in range(n):
        s = int(rs.randint(0, steps))
        e = int(rs.randint(s, min(steps, s + 8) + 1))
        out.append(Request(f"v{k}", int(rs.choice([0, 1, 100, 256, 1000, 4096, 70000, 1 << 20])) + int(rs.randint(0, 3)),
                           s, e))
    return out


def test_plan_exact_small_cases():
    # two buffers live together sit side by side; a third, live after the first dies, reuses it
    p = plan_arena([Request("a", 1000, 0, 1), Request("b", 300, 0, 2), Request("c", 1000, 2, 3)])
    assert p.offsets["a"] % 256 == 0 and p.size == 1024 + 512
    assert p.offsets["c"] == p.offsets["a"]
    assert p.size == p.lower_bound
    assert plan_arena([]).size == 0
    check_plan(p)


def test_plan_random_valid_deterministic_and_bounded():
    rs = np.random.RandomState(0)
    for _ in range(50):
        reqs = _random_requests(rs)
        p = plan_arena(reqs)
        check_plan(p, reqs)
        assert p.size >= p.lower_bound
        assert p.size <= sum(alloc.round_up(r.nbytes) for r in reqs)
        assert plan_arena(reqs).offsets == p.offsets


def test_checker_rejects_100_seeded_corrupt_plans():
    rs = np.random.RandomState(7)
    rejected = 0
    tries = 0
    while rejected < 100:
        tries += 1
        reqs = _random_requests(rs, n=25)
        p = plan_arena(reqs)
        kind = rejected % 4
        offs, sizes, size = dict(p.offsets), dict(p.sizes), p.size
        live = [r for r in reqs if r.nbytes > 0]
        if kind == 0:     # move a buffer onto one it is live with
            pairs = [(x, y) for x in live for y in live if x.name != y.name and x.start <= y.end and y.start <= x.end]
            if not pairs:
                continue
            x, y = pairs[rs.randint(len(pairs))]
            offs[x.name] = offs[y.name]
        elif kind == 1:   # misalign
            r = live[rs.randint(len(live))]
            offs[r.name] += 64
            size = max(size, offs[r.name] + sizes[r.name])
        elif kind == 2:   # arena size off by one granule
            size += 256
        else:             # reserve less than asked
            r = max(live, key=lambda r: r.nbytes)
            sizes[r.name] = alloc.round_up(r.nbytes) - 256
        bad = alloc.ArenaPlan(offs, sizes, size, p.lower_bound, tuple(reqs), p.order)
        with pytest.raises(errors.PlanError) as e:
            check_plan(bad)
        assert e.value.code == "TS1595"
        rejected += 1
    assert tries < 400


def test_arena_cpu_maps_plan_bytes_and_keeps_live_buffers_apart():
    rs = np.random.RandomState(3)
    reqs = [r for r in _random_requests(rs, n=30) if r.nbytes]
    p = plan_arena(reqs)
    mem = CpuMemory(align=256)
    ar = Arena(p, memory=mem)
    assert ar.bytes_mapped == p.size and ar.base % 256 == 0
    # replay the program: each buffer is written with its own byte at its first step and must
    # still hold it at its last step
    steps = max(r.end for r in reqs) + 1
    views = {r.name: ar.tensor(r.name, (r.nbytes,), "uint8") for r in reqs}
    for s in range(steps):
        for k, r in enumerate(reqs):
            if r.start == s:
                views[r.name].numpy()[...] = k % 251
        for k, r in enumerate(reqs):
            if r.end == s:
                assert (views[r.name].numpy() == k % 251).all(), r
    with ar.call():
        ar.release()
        assert not ar.released            # never mid call
    assert ar.released and mem.live_count == 0
    with pytest.raises(errors.UseAfterFree):
        views[reqs[0].name].data_ptr()
    with pytest.raises(errors.PlanError):
        Arena(p, memory=CpuMemory()).tensor("nope", (1,))


# ------------------------------------------------------------------------------- pool (CPU)

def test_pool_cpu_10k_no_leak():
    mem = CpuMemory(align=256)
    pool = CachingPool(mem, release_threshold=1 << 20)
    rs = np.random.RandomState(1)
    live = []
    allocs = 0
    for k in range(20_000):        # 10k allocations and 10k frees
        if live and (len(live) > 50 or (rs.rand() < 0.5 and allocs < 10_000)) or allocs == 10_000:
            if not live:
                break
            pool.free_block(live.pop(rs.randint(len(live))))
        else:
            b = pool.alloc_block(int(rs.choice([1, 100, 513, 4000, 70000])))
            allocs += 1
            assert b.addr % 256 == 0
            live.append(b)
    assert allocs == 10_000
    for b in live:
        pool.free_block(b)
    st = pool.stats
    assert st.live_bytes == 0 and st.cached_bytes <= pool.release_threshold
    assert st.reuses + st.driver_allocs == allocs and st.driver_allocs < 200
    assert mem.live_count == st.driver_allocs - st.driver_frees
    pool.trim(0)
    assert mem.live_count == 0 and pool.stats.reserved_bytes == 0
    with pytest.raises(errors.UseAfterFree):
        pool.free_block(b)


def test_pool_defers_reuse_and_driver_frees_inside_a_call():
    mem = CpuMemory(align=256)
    pool = CachingPool(mem, release_threshold=0)
    with pool.call():
        a = pool.alloc_block(1000)
        pool.free_block(a)
        b = pool.alloc_block(1000)
        assert b.addr != a.addr                  # a freed block is not reused inside the call
        assert pool.trim(0) == 0 and mem.live_count == 2
        pool.free_block(b)
    assert mem.live_count == 0                   # the threshold trim ran at the call boundary


def test_tensor_buffers_return_to_pool():
    pool = alloc.default_pool("cpu")
    before = pool.stats.live_bytes
    t = T.empty((100, 10), "float32", "cpu")
    assert t.data_ptr() % 256 == 0 and pool.stats.live_bytes > before
    del t
    gc.collect()
    assert pool.stats.live_bytes == before
    z = T.zeros((5,), "int32")
    assert (z.numpy() == 0).all()


# ------------------------------------------------------------------------------- CUDA

@needs_cuda
def test_cuda_device_facts():
    from truestar.runtime import cuda
    d = cuda.device(0)
    assert d.sm_count > 0 and d.capability[0] >= 5 and d.total_memory > 0
    assert cuda.driver_version() >= (12, 0)
    assert d.stream().handle != 0 and d.stream() is d.stream()


@needs_cuda
@pytest.mark.parametrize("dt", ["float64", "float32", "float16", "bfloat16", "int64", "int32", "int8", "uint8",
                                "bool", "float8_e4m3fn"])
def test_cuda_transfers_exact(dt):
    rs = np.random.RandomState(5)
    d = T.dtype(dt)
    raw = rs.randint(0, 256, size=(37, 129) + (d.itemsize,), dtype=np.uint8)
    if dt == "bool":
        raw &= 1
    host = raw.view(d.host).reshape(37, 129)
    t = T.from_numpy(host, "cuda", dt=d)
    assert t.device == "cuda:0" and t.dtype is d
    assert t.numpy().tobytes() == host.tobytes()
    assert t[3:20, 5::7].numpy().tobytes() == np.ascontiguousarray(host[3:20, 5::7]).tobytes()
    assert t.T.numpy().tobytes() == np.ascontiguousarray(host.T).tobytes()
    u = T.empty(t.shape, d, "cuda")
    u.copy_(t)                                   # device to device
    assert u.numpy().tobytes() == host.tobytes()
    c = u.cpu()
    assert c.device == "cpu" and c.numpy().tobytes() == host.tobytes()
    back = c.to("cuda")
    assert back.numpy().tobytes() == host.tobytes()


@needs_cuda
def test_cuda_fill_and_empty():
    z = T.zeros((1000, 3), "float32", "cuda")
    assert (z.numpy() == 0).all()
    e = T.empty((0, 4), "float32", "cuda")
    assert e.numpy().shape == (0, 4)


@needs_cuda
def test_cuda_pool_10k_no_leak():
    from truestar.runtime import cuda
    d = cuda.device(0)
    pool = CachingPool(alloc.CudaMemory(d), release_threshold=256 << 20)
    rs = np.random.RandomState(2)
    live = []
    allocs = 0
    for k in range(20_000):        # 10k allocations and 10k frees
        if live and (len(live) > 40 or (rs.rand() < 0.5 and allocs < 10_000)) or allocs == 10_000:
            if not live:
                break
            pool.free_block(live.pop(rs.randint(len(live))))
        else:
            b = pool.alloc_block(int(rs.choice([4, 1000, 65536, 3 << 20])))
            allocs += 1
            assert b.addr % 256 == 0
            live.append(b)
    assert allocs == 10_000
    for b in live:
        pool.free_block(b)
    st = pool.stats
    assert st.live_bytes == 0 and st.reuses + st.driver_allocs == allocs and st.driver_allocs < 200
    assert st.reserved_bytes == st.cached_bytes <= pool.release_threshold
    pool.trim(0)
    assert pool.stats.reserved_bytes == 0 and pool.stats.driver_allocs == pool.stats.driver_frees


@needs_cuda
def test_cuda_arena_is_exact():
    from truestar.runtime import cuda
    rs = np.random.RandomState(9)
    reqs = [r for r in _random_requests(rs, n=30) if r.nbytes]
    p = plan_arena(reqs)
    ar = Arena(p, device="cuda")
    assert ar.bytes_mapped == p.size and ar.base % 256 == 0
    x = ar.tensor(reqs[0].name, (reqs[0].nbytes,), "uint8")
    x.copy_(T.from_numpy(np.full(reqs[0].nbytes, 7, np.uint8)))
    assert (x.numpy() == 7).all()
    ar.release()
    with pytest.raises(errors.UseAfterFree):
        x.numpy()
    cuda.device(0).synchronize()


@needs_cuda
def test_cuda_streams_events():
    from truestar.runtime import cuda
    d = cuda.device(0)
    s = d.new_stream()
    t = T.from_numpy(np.arange(1 << 20, dtype=np.float32), "cuda")
    t.wait_on(s)
    e0, e1 = d.event(timing=True), d.event(timing=True)
    e0.record(s)
    u = T.empty(t.shape, "float32", "cuda")
    u.copy_(t, stream=s)
    e1.record(s)
    e1.synchronize()
    assert e1.query() and s.query() and e0.elapsed_ms(e1) >= 0
    assert np.array_equal(u.numpy(), np.arange(1 << 20, dtype=np.float32))


_PTX_ADD_ONE = r"""
.version 7.0
.target sm_70
.address_size 64
.visible .entry ts_add_one(.param .u64 p, .param .u32 n)
{
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<5>;
  .reg .f32 %f<3>;
  ld.param.u64 %rd1, [p];
  ld.param.u32 %r1, [n];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r5, %r2, %r3, %r4;
  setp.ge.u32 %p1, %r5, %r1;
  @%p1 bra DONE;
  cvta.to.global.u64 %rd2, %rd1;
  mul.wide.u32 %rd3, %r5, 4;
  add.s64 %rd4, %rd2, %rd3;
  ld.global.f32 %f1, [%rd4];
  add.f32 %f2, %f1, 0f3F800000;
  st.global.f32 [%rd4], %f2;
DONE:
  ret;
}
"""


@needs_cuda
def test_cuda_module_load_and_launch_own_ptx():
    from truestar.runtime import cuda
    d = cuda.device(0)
    image = _PTX_ADD_ONE.encode() + b"\0"
    if os.environ.get("CUDA_DISABLE_PTX_JIT") == "1":
        # the suite runs with the driver JIT off (tests/conftest.py, 05-35): load the pinned
        # ptxas cubin of the same text, the form Truestar itself ships
        from truestar.lumen import driver as ldrv, gemm
        pa = gemm.ptxas()
        if pa is None:
            pytest.skip("driver JIT off and no pinned ptxas")
        image, _ = gemm._assemble(_PTX_ADD_ONE, ldrv.arch(0), pa)
    m = d.load_module(image)
    f = m.function("ts_add_one")
    a = np.linspace(-3, 3, 1001).astype(np.float32)
    t = T.from_numpy(a, "cuda")
    s = d.stream()
    t.wait_on(s)
    f.launch((8,), (128,), [("ptr", t), ("u32", 1001)], s)
    t.record(s)
    assert t.numpy().tobytes() == (a + np.float32(1)).tobytes()


@needs_cuda
def test_dlpack_with_torch_zero_copy():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch without CUDA")
    a = np.arange(60, dtype=np.float32).reshape(6, 10)
    t = T.from_numpy(a, "cuda")[1:, 2:]
    tt = torch.from_dlpack(t)
    assert tt.data_ptr() == t.data_ptr() and tt.stride() == t.strides
    assert np.array_equal(tt.cpu().numpy(), a[1:, 2:])
    src = torch.arange(12, dtype=torch.float16, device="cuda").reshape(3, 4)
    u = dlpack.from_dlpack(src)
    assert u.data_ptr() == src.data_ptr() and u.dtype is T.float16
    assert np.array_equal(u.numpy(), src.cpu().numpy())
    c = torch.from_numpy(a)
    v = dlpack.from_dlpack(c)
    assert v.data_ptr() == c.data_ptr() and v.device == "cpu"


# ------------------------------------------------------------------------------- Triton

def _run_helper(mode, outdir):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, os.path.join(HERE, "_native_kernel_run.py"), mode, str(outdir)],
                       capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@needs_cuda
@pytest.mark.skipif(not _triton_ok(), reason="no triton")
def test_triton_kernel_ir_torch_free_bitwise_equal_to_torch_path(tmp_path):
    """Acceptance (D1): Truestar generated Triton kernels (softmax, float32 and float16 matmul)
    run on runtime Tensors in a process where torch is blocked, through int pointers and through
    the JIT, bit for bit equal to the same kernels on the torch executor."""
    pytest.importorskip("torch")
    nd, td = tmp_path / "native", tmp_path / "torch"
    nd.mkdir()
    td.mkdir()
    rn = _run_helper("native", nd)
    assert rn["torch_loaded"] is False
    rt = _run_helper("torch", td)
    assert rt["cases"] == rn["cases"]
    sys.path.insert(0, HERE)
    try:
        import _native_kernel_run as H
    finally:
        sys.path.remove(HERE)
    checked = 0
    for f in sorted(td.iterdir()):
        ref = np.load(f)
        n, out = f.name.split("_")[:2]
        _, arrs = H.inputs(int(n))
        exact = _float64_reference(H.CASES[int(n)][0], arrs)
        assert np.abs(ref.astype(np.float64) - exact).max() < (5e-2 if ref.dtype == np.float16 else 1e-3)
        for v in ("raw", "jit"):
            got = np.load(nd / f.name.replace("_torch.npy", f"_{v}.npy"))
            assert got.dtype == ref.dtype and got.tobytes() == ref.tobytes(), (f.name, v)
            checked += 1
    assert checked == 2 * len(H.CASES)


def _float64_reference(name, arrs):
    if name == "softmax":
        x = arrs["x"].astype(np.float64)
        e = np.exp(x - x.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    return arrs["a"].astype(np.float64) @ arrs["b"].astype(np.float64)


@needs_cuda
@pytest.mark.skipif(not _triton_ok(), reason="no triton")
def test_triton_launches_on_truestar_streams_not_legacy_default(tmp_path):
    r = _run_helper("stream", tmp_path)
    assert r["torch_loaded"] is False and r["values_ok"]
    assert r["seen"] == [r["compute"], r["side"], r["side"]]
    assert 0 not in r["seen"]


@needs_cuda
@pytest.mark.skipif(not _triton_ok(), reason="no triton")
def test_run_kernel_ir_reuses_its_launch_and_repeats_bits():
    from truestar import kernel as K
    from truestar.runtime import triton_launch as TL
    sys.path.insert(0, HERE)
    try:
        import _native_kernel_run as H
    finally:
        sys.path.remove(HERE)
    ck = K.compile(H.kernels()["matmul"], "cuda", tune=False)
    _, arrs = H.inputs(2)
    tin = {k: T.from_numpy(v, "cuda") for k, v in arrs.items()}
    first = TL.run_kernel_ir(ck, tin)["c"].numpy()
    for _ in range(3):
        assert TL.run_kernel_ir(ck, tin)["c"].numpy().tobytes() == first.tobytes()
    assert len(TL._ir_cache[ck]) == 1
    # a view input (transposed b) is a new signature, same values
    bt = T.from_numpy(np.ascontiguousarray(arrs["b"].T), "cuda").T
    got = TL.run_kernel_ir(ck, {"a": tin["a"], "b": bt})["c"].numpy()
    assert len(TL._ir_cache[ck]) == 2
    assert np.abs(got.astype(np.float64) - arrs["a"].astype(np.float64) @ arrs["b"].astype(np.float64)).max() < 1e-3
    with pytest.raises(errors.TritonLaunchError):
        TL.run_kernel_ir(ck, {"a": T.from_numpy(arrs["a"]), "b": tin["b"]})     # a CPU input


@needs_cuda
@pytest.mark.skipif(not _triton_ok(), reason="no triton")
def test_torch_free_driver_keeps_tritons_benchmark_path_when_torch_is_loaded(monkeypatch):
    """The torch free driver is process wide once installed. With torch loaded, Triton's do_bench
    and its L2 flush buffer (the autotuner of torch based code) work as with Triton's own driver;
    without torch they are refused with TS1597 (was TS1597 in both cases: 16 tests of a full suite
    failed after a native launch test installed the driver)."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no torch CUDA")
    import triton
    import triton.language as tl
    from triton.testing import do_bench
    from truestar.runtime import triton_launch as TL

    @triton.jit
    def _fill(p, n, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)
        tl.store(p + i, 1.0, mask=i < n)

    drv = TL.install_driver()
    assert triton.runtime.driver.active is drv
    x = torch.zeros(1000, device="cuda")
    ms = do_bench(lambda: _fill[(4,)](x, 1000, B=256), warmup=1, rep=2)
    assert ms == ms and ms >= 0.0 and bool((x == 1).all())
    assert drv.get_empty_cache_for_benchmark().is_cuda
    monkeypatch.setattr(type(drv), "_torch", staticmethod(lambda: None))
    for ask in (drv.get_benchmarker, drv.get_empty_cache_for_benchmark, drv.get_device_interface):
        with pytest.raises(errors.TritonLaunchError, match="TS1597"):
            ask()


@needs_cuda
@pytest.mark.skipif(not _triton_ok(), reason="no triton")
@pytest.mark.parametrize("prod", ["ieee", "x3"])
def test_float32_attention_bits_equal_torch_path_in_both_product_modes(tmp_path, prod):
    """Fail before (TRUESTAR_ATTENTION_F32=ieee): the runtime plans inside
    target_limits, which made _nvidia_target False, so on NVIDIA it took the AMD float32 attention
    tile (N 70: 64x32 against the torch path's 32x32; 1024 and 2048 likewise) and other bits. Now the
    runtime's target is NVIDIA and both paths give the same bits at N 70, 1024 and 2048."""
    env = dict(os.environ, TRUESTAR_ATTENTION_F32=prod)
    outs = {}
    for mode in ("native", "torch"):
        d = tmp_path / mode
        d.mkdir()
        r = subprocess.run([sys.executable, os.path.join(HERE, "_native_attn_run.py"), mode, str(d)],
                           capture_output=True, text=True, env=env, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        if mode == "native":
            assert "torch_loaded False" in r.stdout
        outs[mode] = d
    for f in sorted(outs["torch"].iterdir()):
        a, b = np.load(f), np.load(outs["native"] / f.name)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), (prod, f.name, int((a != b).sum()))


@needs_cuda
@pytest.mark.skipif(not _triton_ok(), reason="no triton")
@pytest.mark.parametrize("prod", ["ieee", "x3"])
def test_float32_attention_bits_equal_torch_path_on_a_simulated_t4(tmp_path, prod):
    """Fail before: inside target_limits _sm75 was False, so
    the torch free runtime on a T4 planned the non T4 forward tile (f32 d64: 128x32 s3 against the torch
    path's 64x32 s1) and other bits. Now the runtime passes its device's capability to target_limits and
    both paths plan the sm_75 blocks: both run here on this GPU with a simulated T4 (sm_75, 64 KiB) and
    give the same bytes at N 70, 1024 and 2048."""
    env = dict(os.environ, TRUESTAR_ATTENTION_F32=prod, TRUESTAR_SIM_T4="1")
    outs = {}
    for mode in ("native", "torch"):
        d = tmp_path / mode
        d.mkdir()
        r = subprocess.run([sys.executable, os.path.join(HERE, "_native_attn_run.py"), mode, str(d)],
                           capture_output=True, text=True, env=env, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        if mode == "native":
            assert "torch_loaded False" in r.stdout
        outs[mode] = d
    for f in sorted(outs["torch"].iterdir()):
        a, b = np.load(f), np.load(outs["native"] / f.name)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), (prod, f.name, int((a != b).sum()))
