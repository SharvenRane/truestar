"""The GPU half of the exact data parallel tests (OWED_GPU.md): ExactDataParallel on CUDA or ROCm ranks.

On a box with 2 or more GPUs (``torch.cuda.device_count() >= 2``) these run for real: one process per
GPU, a ``nccl`` process group (RCCL on a ROCm build of torch), the model and its gradients on the GPU,
and ``TorchDistTransport(device="cuda")``, so the integer all reduce moves device buffers. The single
process reference is the same trainer at W = 1 on cuda:0 of the same box. With fewer GPUs they skip,
owed to the multi GPU booking.

* test_gpu_ranks_equal_single_gpu: parameter, gradient and loss bits after 3 steps at W = 2 and at
  every GPU of the box equal the W = 1 run, in bytes and native mode.
* test_gpu_resume_at_another_world_size: 2 steps at W = 2, a checkpoint, 1 more step at W = 1 equals
  3 uninterrupted W = 1 steps.
"""

import os

# before any CUDA matmul of the process: cuBLAS reads it once (ExactDataParallel._unit_streams)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch
from torch import nn

OWED = "owed: needs the multi GPU booking (OWED_GPU.md)"
N_GPU = torch.cuda.device_count() if torch.cuda.is_available() else 0
needs_2gpu = pytest.mark.skipif(N_GPU < 2 or not torch.distributed.is_available()
                                or not torch.distributed.is_nccl_available(),
                                reason=f"{OWED}: {N_GPU} GPU(s) here, 2 or more with NCCL or RCCL needed")
UNITS, ROWS, STEPS = 8, 16, 3


def _model(device):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 1)).to(device)
    return m, torch.optim.AdamW(m.parameters(), lr=1e-2)


def _loss(m, batch):
    x, y = batch
    return ((m(x) - y) ** 2).mean()


def _batches(device):
    g = torch.Generator().manual_seed(1)
    return [(torch.randn(ROWS, 8, generator=g).to(device), torch.randn(ROWS, 1, generator=g).to(device))
            for _ in range(STEPS)]


def _train(transport, device, mode, steps, ckpt=None, resume=None):
    from truestar.parallel.exact_dp import ExactDataParallel

    m, opt = _model(device)
    kw = {"mode": "native", "overlap": True, "bucket_entries": 64} if mode == "overlap" else {"mode": mode}
    if mode == "overlap":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)   # TS1948 otherwise
    if resume:
        dp = ExactDataParallel.load(resume, m, opt, _loss, transport=transport, **kw)
    else:
        dp = ExactDataParallel(m, opt, _loss, units=UNITS, transport=transport, **kw)
    out = []
    for b in _batches(device)[dp.step_count:dp.step_count + steps]:
        r = dp.step(b)
        out.append((r.loss.hex(), r.grads_sha256, r.params_sha256))
    if ckpt:
        dp.save(ckpt)
    return out


def _rank(rank, world, d, mode, steps, ckpt):
    import torch.distributed as dist

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.transport import TorchDistTransport

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=file_init_method(os.path.join(d, "init")), rank=rank,
                            world_size=world)
    try:
        res = _train(TorchDistTransport(device=f"cuda:{rank}"), f"cuda:{rank}", mode, steps, ckpt)
        torch.save(res, os.path.join(d, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _spawn(tmp_path, world, mode, steps, ckpt=None):
    import torch.multiprocessing as mp

    d = str(tmp_path / f"w{world}{mode}")
    os.makedirs(d, exist_ok=True)
    mp.start_processes(_rank, args=(world, d, mode, steps, ckpt), nprocs=world, start_method="spawn", join=True)
    return [torch.load(os.path.join(d, f"rank{r}.pt")) for r in range(world)]


def _ref(steps=STEPS):
    from truestar.parallel.transport import LoopbackTransport

    return _train(LoopbackTransport(), "cuda:0", "bytes", steps)


@needs_2gpu
@pytest.mark.parametrize("world", sorted({2, N_GPU}) if N_GPU >= 2 else [2])
@pytest.mark.parametrize("mode", ["bytes", "native", "overlap"])
def test_gpu_ranks_equal_single_gpu(tmp_path, world, mode):
    if UNITS % world:
        pytest.skip(f"{UNITS} units do not split over {world} GPUs")
    ref = _ref()
    got = _spawn(tmp_path, world, mode, STEPS)
    for r, res in enumerate(got):
        assert res == ref, f"rank {r} of {world} differs from the single GPU run"


@needs_2gpu
def test_gpu_resume_at_another_world_size(tmp_path):
    from truestar.parallel.transport import LoopbackTransport

    ckpt = str(tmp_path / "exact.ckpt")
    first = _spawn(tmp_path, 2, "bytes", 2, ckpt)
    rest = _train(LoopbackTransport(), "cuda:0", "bytes", 1, resume=ckpt)
    assert first[0] + rest == _ref()


# The grid arithmetic on the device (fixedpoint.work_device): the same bits as on the CPU, and no host copy.

needs_cuda = pytest.mark.skipif(N_GPU < 1, reason="needs a CUDA or ROCm GPU")


def _hard_values(dtype):
    g = torch.Generator().manual_seed(5)
    x = torch.randn(5000, generator=g, dtype=torch.float64) * torch.exp2(torch.randint(-60, 60, (5000,), generator=g)
                                                                           .to(torch.float64))
    tiny = torch.finfo(dtype).tiny
    special = torch.tensor([0.0, -0.0, tiny, -tiny, tiny / 4, torch.finfo(dtype).max, -torch.finfo(dtype).max,
                            1.0, -1.0, 2.5, -2.5, 3.5], dtype=torch.float64)
    fin = torch.finfo(dtype).max
    return torch.cat([x.clamp(-fin, fin), special]).to(dtype)   # finite: TS1940 refuses inf before encode


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
def test_grid_on_device_equals_grid_on_cpu(dtype):
    from truestar.parallel import fixedpoint as fp

    vals = [_hard_values(dtype), _hard_values(dtype)[:1500].flip(0) / 3, torch.zeros(7, dtype=dtype)]
    plan = fp.ScalePlan.of(vals, block=256)
    units = 6
    e_cpu = fp.block_exponents(vals, plan)
    e_dev = fp.block_exponents([v.cuda() for v in vals], plan)
    assert e_dev.device.type == "cuda" and e_dev.cpu().equal(e_cpu)
    s = fp.shifts(e_cpu, units)
    q_cpu = fp.encode(vals, plan, s)
    q_dev = fp.encode([v.cuda() for v in vals], plan, s.cuda())
    assert q_dev.device.type == "cuda" and q_dev.cpu().equal(q_cpu)
    total = q_cpu * units - 5 * q_cpu.flip(0)        # an integer sum of 6 units' worth, still in range
    dt = [v.dtype for v in vals]
    d_cpu = fp.decode(total, plan, s, divisor=units, dtypes=dt)
    d_dev = fp.decode(total.cuda(), plan, s.cuda(), divisor=units, dtypes=dt)
    # the division by the unit count is correctly rounded on both (CUDA divides by a Python scalar
    # through its reciprocal, one ulp off for -5 / 6); Python's float division is the referee
    if dtype == torch.float64:
        x = d_cpu[0]
        k = plan.block_index()[:200]
        want = [float(int(t)) * 2.0 ** -int(s[b]) / units for t, b in zip(total[:200].tolist(), k.tolist())]
        assert x[:200].tolist() == want
    for a, b in zip(d_cpu, d_dev):
        assert b.device.type == "cuda"
        assert a.view(torch.uint8).equal(b.cpu().view(torch.uint8)) if a.numel() else b.numel() == 0


@needs_cuda
def test_padded_grid_on_device_equals_flat_grid_on_cpu():
    from truestar.parallel import fixedpoint as fp

    vals = [_hard_values(torch.float32)[:3000], torch.zeros(0), _hard_values(torch.float32)[:1].double(),
            _hard_values(torch.bfloat16)[:777]]
    plan = fp.ScalePlan.of(vals, block=128)
    grid = fp.PaddedGrid(plan, "cuda:0")
    buf = grid.pack([v.cuda() for v in vals])
    e = fp.block_exponents(vals, plan)
    assert grid.exponents(buf).cpu().equal(e)
    s = fp.shifts(e, 12)
    q = fp.encode(vals, plan, s)
    qp = grid.encode(buf, s.cuda())
    unpadded = torch.cat([qp[st:st + n] for st, n in zip(grid.starts, plan.sizes)]).cpu()
    assert unpadded.equal(q)
    dt = [v.dtype for v in vals]
    want = fp.decode(q * 12, plan, s, divisor=12, dtypes=dt)
    got = grid.decode(qp * 12, s.cuda(), divisor=12, dtypes=dt)
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and a.view(torch.uint8).equal(b.cpu().contiguous().view(torch.uint8))


@needs_cuda
def test_padded_grid_kernels_equal_the_flat_grid():
    """The CUDA kernels of the padded grid (block max on the bits, fused encode and accumulate, fused
    decode) against the reference functions on the CPU, bit for bit, on adversarial values, block sizes
    1, 7 and 1024, float32 and float64 buffers."""
    import importlib.util

    from truestar.parallel import gridkernels

    assert gridkernels.available(torch.device("cuda:0"))
    path = os.path.join(os.path.dirname(__file__), "test_exact_dp.py")
    spec = importlib.util.spec_from_file_location("test_exact_dp_for_gpu", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.check_grid_fast_path("cuda:0")


@needs_cuda
def test_unit_gradients_stay_on_the_device():
    from truestar.parallel.exact_dp import ExactDataParallel

    m, opt = _model("cuda:0")
    dp = ExactDataParallel(m, opt, _loss, units=UNITS)
    g = dp._unit_grads(_batches("cuda:0")[0], 0)
    assert g.device.type == "cuda" and g.dtype == torch.float32   # float32 gradients and loss: exact


def _bench_module():
    import importlib.util

    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "bench_dist_scaling.py")
    spec = importlib.util.spec_from_file_location("bench_dist_scaling_for_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wide_rank(rank, world, d, overlap):
    import torch.distributed as dist

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.exact_dp import ExactDataParallel
    from truestar.parallel.transport import TorchDistTransport

    bm = _bench_module()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)   # see the test's docstring
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=file_init_method(os.path.join(d, "init")), rank=rank,
                            world_size=world)
    try:
        dev = f"cuda:{rank}"
        cfg = {"d": 512, "layers": 8, "heads": 8, "vocab": 16384, "seq": 256, "batch": 32, "dropout": 0.1}
        torch.manual_seed(0)
        m = bm.build_model(cfg).to(dev)
        opt, _ = bm.adamw(m.parameters())
        dp = ExactDataParallel(m, opt, bm.lm_loss, units=4, transport=TorchDistTransport(device=dev), mode="native",
                               overlap=overlap)
        g = torch.Generator().manual_seed(3)
        out = []
        for _ in range(2):
            b = tuple(torch.randint(0, cfg["vocab"], (32, cfg["seq"]), generator=g).to(dev) for _ in range(2))
            out.append(dp.step(b).params_sha256)
        torch.save(out, os.path.join(d, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


@needs_2gpu
@pytest.mark.parametrize("world", [2, 4])
def test_overlapped_sum_with_large_buckets_equals_the_flat_sum(tmp_path, world):
    """The 33.7M parameter GPT of scripts/bench_dist_scaling.py in buckets of 4M entries: the backward's
    kernels run while a bucket's int64 reduce scatter is in flight, and the overlapped sum gives the flat
    sum's bits. It needs deterministic kernels: with torch's default dispatch a backward kernel of this
    model gave different bits whenever NCCL kernels shared the SMs with it (three runs, three hashes,
    while the flat path, which runs no collective during the backward, kept one)."""
    import torch.multiprocessing as mp

    if world > N_GPU:
        pytest.skip(f"needs {world} GPUs")
    res = {}   # W = 4: one unit per rank, the exchange; W = 2: two units per rank, the exchange as well
    for overlap in (False, True):
        d = str(tmp_path / f"wide{overlap}")
        os.makedirs(d)
        mp.start_processes(_wide_rank, args=(world, d, overlap), nprocs=world, start_method="spawn", join=True)
        res[overlap] = [torch.load(os.path.join(d, f"rank{r}.pt")) for r in range(world)]
    assert all(r == res[False][0] for r in res[False] + res[True]), {k: [[h[:12] for h in r] for r in v] for k, v in res.items()}


def _nondet_rank(rank, world, d):
    import torch.distributed as dist

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.exact_dp import ExactDataParallel
    from truestar.parallel.fixedpoint import FixedPointError
    from truestar.parallel.transport import TorchDistTransport

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=file_init_method(os.path.join(d, "init")), rank=rank,
                            world_size=world)
    try:
        dev = f"cuda:{rank}"
        torch.manual_seed(0)
        m = torch.nn.Linear(8, 4).to(dev)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        dp = ExactDataParallel(m, opt, lambda mm, b: mm(b).square().mean(), units=2,
                               transport=TorchDistTransport(device=dev), mode="native", overlap=True)
        before = [p.detach().clone() for p in m.parameters()]
        x = torch.ones(4, 8, device=dev)
        torch.use_deterministic_algorithms(False)
        try:
            dp.step(x)
            got = "stepped"
        except FixedPointError as exc:
            got = exc.code if hasattr(exc, "code") else str(exc)[:8]
        same = all(torch.equal(a, p) for a, p in zip(before, m.parameters()))
        torch.use_deterministic_algorithms(True)
        dp.step(x)                     # then the step runs
        torch.save({"got": got, "same": same, "steps": dp.step_count}, os.path.join(d, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


@needs_2gpu
def test_overlap_without_deterministic_algorithms_is_refused_on_cuda_ranks(tmp_path):
    """The overlapped sum on CUDA ranks refuses a step under torch's default dispatch with TS1948 (the
    backward's bits could depend on the collectives beside it), leaves the parameters as they were, and
    steps once deterministic algorithms are on."""
    import torch.multiprocessing as mp

    d = str(tmp_path)
    mp.start_processes(_nondet_rank, args=(2, d), nprocs=2, start_method="spawn", join=True)
    for r in range(2):
        res = torch.load(os.path.join(d, f"rank{r}.pt"))
        assert "TS1948" in res["got"] and res["same"] and res["steps"] == 1, res


@needs_cuda
@pytest.mark.parametrize("divisor", [1, 2, 3, 4, 6, 8, 12])
def test_decode_kernel_equals_the_cpu_decode_for_every_unit_count(divisor):
    """The fused decode kernel against the CPU decode for unit counts 1 to 12, float32 and float64 out.
    units = 2 divides by 2**1, and Triton turned the exponent 1 into a constant the kernel could not
    convert (a CompilationError on the first CUDA step of a 2 unit run)."""
    from truestar.parallel import fixedpoint as fp

    sizes = (3000, 1024, 5)
    params = [torch.zeros(n) for n in sizes]
    plan = fp.ScalePlan.of(params, 1024)
    grid, cpu = fp.PaddedGrid(plan, "cuda:0"), fp.PaddedGrid(plan, "cpu")
    g = torch.Generator().manual_seed(divisor)
    total = torch.randint(-(1 << 40), 1 << 40, (grid.numel,), generator=g, dtype=torch.int64)
    s = torch.randint(-20, 40, (grid.nblocks,), generator=g, dtype=torch.int64)
    for dt in (torch.float32, torch.float64):
        got = grid.decode_of(total.cuda(), s.cuda(), divisor, dt).cpu()
        want = cpu.decode_of(total, s, divisor, dt)
        assert torch.equal(got.view(torch.int32 if dt == torch.float32 else torch.int64),
                           want.view(torch.int32 if dt == torch.float32 else torch.int64)), (divisor, dt)


@needs_cuda
@pytest.mark.parametrize("overlap", [False, True])
def test_units_side_by_side_on_streams_have_the_bits_of_units_in_turn(overlap):
    """Under deterministic algorithms a rank's units run side by side on their own CUDA streams; the
    33.7M bench GPT (dropout on) gives the parameter and gradient hashes of the units run in turn."""
    from truestar.parallel.exact_dp import ExactDataParallel

    bm = _bench_module()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        cfg = {"d": 512, "layers": 8, "heads": 8, "vocab": 16384, "seq": 256, "batch": 32, "dropout": 0.1}
        g = torch.Generator().manual_seed(3)
        data = [tuple(torch.randint(0, cfg["vocab"], (32, cfg["seq"]), generator=g).cuda() for _ in range(2))
                for _ in range(2)]
        out = {}
        for side in (True, False):
            torch.manual_seed(0)
            m = bm.build_model(cfg).cuda()
            opt, _ = bm.adamw(m.parameters())
            dp = ExactDataParallel(m, opt, bm.lm_loss, units=4, overlap=overlap, mode="native")
            if not side:
                dp._unit_streams = lambda n, least=2: None
            out[side] = [(r.loss, r.params_sha256, r.grads_sha256) for r in (dp.step(b) for b in data)]
            if side:
                assert getattr(dp, "_streams", None), "the units did not run on streams"
        assert out[True] == out[False]
    finally:
        torch.use_deterministic_algorithms(was)


@needs_cuda
def test_unit_side_stream_has_the_highest_priority_with_more_than_one_rank():
    """With W > 1 the earlier units run on a side stream of the highest priority (they finish first and
    their exchange overlaps the last unit's pass); at W = 1 on a stream of the default priority."""
    from truestar.parallel.exact_dp import ExactDataParallel

    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        m, opt = _model("cuda:0")
        dp = ExactDataParallel(m, opt, _loss, units=UNITS)
        low = dp._unit_streams(2)[0].priority
        dp.world = 2                                  # the stream choice reads the world size alone
        high = dp._unit_streams(2)[0].priority
    finally:
        torch.use_deterministic_algorithms(was)
    assert low == 0 and high < 0, (low, high)


_LATE_CONFIG = r"""
import os, sys, warnings, torch
if sys.argv[1] == "late":
    m = torch.nn.Linear(8, 1).cuda()
    m(torch.randn(16, 8, device="cuda")).sum().backward()   # cuBLAS starts before the variable
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)
from truestar.parallel.exact_dp import ExactDataParallel
m = torch.nn.Linear(8, 1).cuda()
dp = ExactDataParallel(m, torch.optim.SGD(m.parameters(), lr=0.1), lambda mm, b: mm(b).square().mean(), units=4)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    used = dp._unit_streams(4) is not None
print("RESULT", used, any("CUBLAS_WORKSPACE_CONFIG" in str(x.message) for x in w))
"""


@needs_cuda
def test_units_run_in_turn_with_a_warning_when_cublas_started_before_its_config():
    """A process whose first CUDA matmul ran before CUBLAS_WORKSPACE_CONFIG was set gets weight gradients
    on two streams that differ from the same gradients in turn (A10G): the probe of the first side stream
    sees it, the units run in turn and a RuntimeWarning names the variable. A process that set it first
    runs its units side by side without a warning."""
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "CUBLAS_WORKSPACE_CONFIG"}
    env["PYTHONPATH"] = os.path.join(os.path.dirname(__file__), "..", "src")
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    got = {}
    for case in ("late", "first"):
        out = subprocess.run([sys.executable, "-c", _LATE_CONFIG, case], env=env, capture_output=True, text=True,
                             timeout=300)
        line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT")]
        assert line, out.stderr[-2000:]
        got[case] = line[0]
    assert got["first"] == "RESULT True False", got
    # late: the probe decides from the bits this GPU gives. On the A10G two streams differ (in turn, with
    # the warning); on the L40S they are equal for this model (side by side, no warning). Either way the
    # warning comes exactly when the units fall back to running in turn.
    assert got["late"] in ("RESULT False True", "RESULT True False"), got


@needs_cuda
@pytest.mark.parametrize("chunk", [7, 1000, 1 << 20, 1 << 24])
def test_streamed_digest_equals_the_byte_digest(chunk):
    """state_sha256 of a CUDA model copies to the host in chunks on a stream of its own and hashes each
    chunk once copied: the digest of the names, dtypes, shapes and bytes taken one tensor at a time, at
    every chunk size (a chunk boundary inside a tensor, at its end, a tensor of 7 bytes), float32 and
    float16 with buffers; the copies ran on the digest's own stream."""
    import hashlib

    import truestar.parallel.exact_dp as X

    def ref(model):
        h = hashlib.sha256()
        for name, t in model.state_dict().items():
            h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
            h.update(X._tensor_bytes(t))
        return h.hexdigest()

    old = X._HASH_CHUNK
    X._HASH_CHUNK = chunk
    try:
        torch.manual_seed(0)
        for m in (nn.Sequential(nn.Linear(3, 5), nn.BatchNorm1d(5)).cuda().half(),
                  nn.Sequential(nn.Embedding(1000, 64), nn.LayerNorm(64), nn.Linear(64, 7)).cuda()):
            assert X.state_sha256(m) == ref(m), chunk
    finally:
        X._HASH_CHUNK = old
    assert any(k[1] == "params" for k in X._COPY_STREAMS)
