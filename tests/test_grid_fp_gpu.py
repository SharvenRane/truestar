"""The GPU half of the device replica fingerprint and the int32 grid (OWED_GPU.md).

* The fingerprint's Triton kernel on CUDA gives the CPU torch lanes (and the Python definition) for
  every dtype and length, and a model's fingerprint on the GPU equals its fingerprint on the CPU.
* ExactDataParallel(replica_check="fingerprint") on cuda:0 trains the bits of the sha256 check.
* The padded grid's CUDA kernels with the int32 grid's shifts give the CPU reference integers, every
  partial sum fits int32.
* On 2 or more GPUs (nccl): grid="int32" at W = 2 and at every GPU of the box, flat and overlapped,
  with either replica check, equals the W = 1 run on cuda:0; and on the 33.7M parameter bench model
  the overlapped int32 sum equals the flat int32 sum at W = 2 and 4.
With fewer GPUs these skip, owed to the multi GPU booking."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch

from test_exact_dp_gpu import N_GPU, OWED, _batches, _bench_module, _hard_values, _loss, _model, needs_2gpu

needs_cuda = pytest.mark.skipif(N_GPU < 1, reason=f"{OWED}: needs a CUDA or ROCm GPU")
UNITS = 8


@needs_cuda
@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int64,
                                torch.uint8, torch.bool], ids=str)
@pytest.mark.parametrize("n", [1, 3, 4095, 4097, 1 << 20, (1 << 22) + 5])
def test_triton_lanes_on_cuda_equal_the_cpu_lanes(dt, n):
    from truestar.parallel import fingerprint as F

    assert F.triton_ready(torch.device("cuda:0")), "the fingerprint kernel did not build"
    g = torch.Generator().manual_seed(n)
    x = torch.randn(n, generator=g) * 1000
    t = (x > 0) if dt == torch.bool else x.to(dt)
    w = F.words(t)
    s0, s1 = F.salts(2, "p", t)
    cpu = F._lanes_torch(w, s0, s1)
    dev = F.lanes(w.cuda(), s0, s1)
    assert dev.device.type == "cuda" and torch.equal(dev.cpu(), cpu)
    assert torch.equal(F._lanes_torch(w.cuda(), s0, s1).cpu(), cpu)          # the torch path on CUDA too
    if n < 5000:
        assert tuple(int(v) & F._M64 for v in cpu.tolist()) == F.lanes_reference(w.tolist(), s0, s1)


@needs_cuda
def test_a_models_fingerprint_on_the_gpu_equals_its_fingerprint_on_the_cpu():
    from truestar.parallel import fingerprint as F

    bm = _bench_module()
    cfg = {"d": 256, "layers": 2, "heads": 4, "vocab": 4096, "seq": 64, "batch": 4, "dropout": 0.1}
    torch.manual_seed(0)
    m = bm.build_model(cfg)
    cpu = F.state_fingerprint(m)
    m.cuda()
    assert F.state_fingerprint(m) == cpu
    assert F.state_fingerprint(m, use_triton=False) == cpu
    with torch.no_grad():
        next(m.parameters()).view(-1)[123] = torch.nextafter(next(m.parameters()).view(-1)[123],
                                                             torch.tensor(1e9, device="cuda"))
    assert F.state_fingerprint(m) != cpu


def _run(transport, device, grid="int64", check="sha256", overlap=False, steps=3):
    from truestar.parallel.exact_dp import ExactDataParallel

    m, opt = _model(device)
    kw = {"mode": "native", "overlap": True, "bucket_entries": 64} if overlap else {"mode": "native"}
    if overlap:
        torch.use_deterministic_algorithms(True)
    dp = ExactDataParallel(m, opt, _loss, units=UNITS, transport=transport, grid=grid, replica_check=check, **kw)
    out = []
    for b in _batches(device)[:steps]:
        r = dp.step(b)
        out.append(r.loss.hex())
    from truestar.parallel.exact_dp import state_sha256
    return {"losses": out, "sha": state_sha256(m)}


@needs_cuda
@pytest.mark.parametrize("grid", ["int64", "int32"])
def test_the_fingerprint_check_on_cuda_trains_the_bits_of_the_sha256_check(grid):
    from truestar.parallel.transport import LoopbackTransport

    a = _run(LoopbackTransport(), "cuda:0", grid, "sha256")
    b = _run(LoopbackTransport(), "cuda:0", grid, "fingerprint")
    assert a == b


@needs_cuda
def test_grid_kernels_with_int32_shifts_equal_the_cpu_reference():
    from truestar.parallel import fixedpoint as fp

    units = 256
    vals = [_hard_values(torch.float32)[:3000], _hard_values(torch.bfloat16)[:777]]
    plan = fp.ScalePlan.of(vals, block=128)
    grid = fp.PaddedGrid(plan, "cuda:0")
    buf = grid.pack([v.cuda() for v in vals])
    e = fp.block_exponents(vals, plan)
    s = fp.shifts(e, units, fp.GRID_BITS["int32"])
    q = fp.encode(vals, plan, s)
    qp = grid.encode(buf, s.cuda())
    assert torch.cat([qp[st:st + n] for st, n in zip(grid.starts, plan.sizes)]).cpu().equal(q)
    rows = torch.stack([buf] * units)
    acc = grid.encode_rows_of(rows, s.cuda())            # 256 units at the block maxima: the lemma's edge
    assert int(acc.abs().max()) < 2 ** 31 and acc.equal(qp * units)
    dt = [v.dtype for v in vals]
    got = grid.decode(acc.to(torch.int32).to(torch.int64), s.cuda(), divisor=units, dtypes=dt)
    want = fp.decode(q * units, plan, s, divisor=units, dtypes=dt)
    for a, b in zip(want, got):
        assert a.view(torch.uint8).equal(b.cpu().contiguous().view(torch.uint8))


def _rank(rank, world, d, grid, check, overlap):
    import torch.distributed as dist

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.transport import TorchDistTransport

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=file_init_method(os.path.join(d, "init")), rank=rank,
                            world_size=world)
    try:
        res = _run(TorchDistTransport(device=f"cuda:{rank}"), f"cuda:{rank}", grid, check, overlap)
        torch.save(res, os.path.join(d, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


@needs_2gpu
@pytest.mark.parametrize("world", sorted({2, N_GPU}) if N_GPU >= 2 else [2])
@pytest.mark.parametrize("check", ["sha256", "fingerprint"])
@pytest.mark.parametrize("overlap", [False, True])
def test_int32_grid_on_gpu_ranks_equals_one_gpu(tmp_path, world, check, overlap):
    import torch.multiprocessing as mp

    from truestar.parallel.transport import LoopbackTransport

    if UNITS % world:
        pytest.skip(f"{UNITS} units do not split over {world} GPUs")
    ref = _run(LoopbackTransport(), "cuda:0", "int32")
    d = str(tmp_path)
    mp.start_processes(_rank, args=(world, d, "int32", check, overlap), nprocs=world, start_method="spawn", join=True)
    for r in range(world):
        assert torch.load(os.path.join(d, f"rank{r}.pt")) == ref, f"rank {r} of {world}"


def _wide_rank(rank, world, d, overlap):
    import torch.distributed as dist

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.exact_dp import ExactDataParallel
    from truestar.parallel.transport import TorchDistTransport

    bm = _bench_module()
    torch.use_deterministic_algorithms(True)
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
                               overlap=overlap, grid="int32", replica_check="fingerprint")
        g = torch.Generator().manual_seed(3)
        out = []
        for _ in range(2):
            b = tuple(torch.randint(0, cfg["vocab"], (32, cfg["seq"]), generator=g).to(dev) for _ in range(2))
            out.append(dp.step(b).params_fp)
        torch.save(out, os.path.join(d, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


@needs_2gpu
@pytest.mark.parametrize("world", [2, 4])
def test_overlapped_int32_sum_on_the_bench_model_equals_the_flat_int32_sum(tmp_path, world):
    import torch.multiprocessing as mp

    if world > N_GPU:
        pytest.skip(f"needs {world} GPUs")
    res = {}
    for overlap in (False, True):
        d = str(tmp_path / f"w{overlap}")
        os.makedirs(d)
        mp.start_processes(_wide_rank, args=(world, d, overlap), nprocs=world, start_method="spawn", join=True)
        res[overlap] = [torch.load(os.path.join(d, f"rank{r}.pt")) for r in range(world)]
    assert all(r == res[False][0] for r in res[False] + res[True]), res
