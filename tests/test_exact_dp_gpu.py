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
    if resume:
        dp = ExactDataParallel.load(resume, m, opt, _loss, transport=transport, mode=mode)
    else:
        dp = ExactDataParallel(m, opt, _loss, units=UNITS, transport=transport, mode=mode)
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
@pytest.mark.parametrize("mode", ["bytes", "native"])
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
def test_unit_gradients_stay_on_the_device():
    from truestar.parallel.exact_dp import ExactDataParallel

    m, opt = _model("cuda:0")
    dp = ExactDataParallel(m, opt, _loss, units=UNITS)
    g = dp._unit_grads(_batches("cuda:0")[0], 0)
    assert g.device.type == "cuda" and g.dtype == torch.float64
