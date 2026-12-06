"""The GPU half of the transport bit transparency tests (OWED_GPU.md): NCCL on CUDA, RCCL on ROCm, and
a mixed vendor pair whose bytes travel over gloo (TCP) with host staging.

On a box with 2 or more GPUs (``torch.cuda.device_count() >= 2``) these run for real: one process per
GPU, a ``nccl`` process group (RCCL on a ROCm build of torch), and ``TorchDistTransport(device="cuda")``,
so every identity path moves device buffers. With fewer GPUs they skip, owed to the multi GPU booking.

* test_device_identity_paths_are_bit_transparent: check_bit_transparency on NCCL or RCCL device
  buffers, at 2 GPUs and at every GPU of the box.
* test_device_bytes_mode_equals_native_mode: exact_all_reduce mode="bytes" equals mode="native" equals
  the exact Python integer sum and max, on device buffers.
* test_device_staged_gloo_is_bit_transparent: the byte path a mixed vendor job uses (device to host,
  gloo over TCP, host to device), checked on one vendor's GPUs.
* test_int64_all_reduce_throughput: measures int64 against float32 all reduce time on NCCL or RCCL and
  writes the numbers; it asserts nothing about them (no number is known yet).
* test_mixed_vendor_pair_is_bit_transparent: one NVIDIA and one AMD process joined over TCP (set
  TRUESTAR_MIXED_INIT, TRUESTAR_MIXED_RANK, TRUESTAR_MIXED_WORLD on each host).
"""

import json
import os
import time

import pytest
import torch

from truestar.parallel.transport import Transport, check_bit_transparency, exact_all_reduce

OWED = "owed: needs the multi GPU booking (OWED_GPU.md)"
N_GPU = torch.cuda.device_count() if torch.cuda.is_available() else 0
VENDOR = "amd" if getattr(torch.version, "hip", None) else "nvidia"
needs_2gpu = pytest.mark.skipif(N_GPU < 2 or not torch.distributed.is_available()
                                or not torch.distributed.is_nccl_available(),
                                reason=f"{OWED}: {N_GPU} GPU(s) here, 2 or more with NCCL or RCCL needed")
I64_MAX = (1 << 63) - 1
TIMEOUT = 300


def _worlds():
    return sorted({2, N_GPU}) if N_GPU >= 2 else [2]


class StagedTransport(Transport):
    """A byte path between vendors: every buffer starts on this rank's GPU, is copied to the host,
    crosses gloo (TCP), and is copied back to the receiving GPU, then read back for the comparison."""

    def __init__(self, inner: Transport, device: str) -> None:
        self.inner, self.device = inner, torch.device(device)
        self.rank, self.world = inner.rank, inner.world
        # the name goes into the bit transparency report, which must be the same dict on every rank:
        # it names the kind of staging, never this rank's device index or vendor
        self.name = f"staged({inner.name}, through {self.device.type} memory)"

    def _out(self, buf):
        return buf.to(self.device).cpu()

    def _in(self, buf):
        return buf.to(self.device).cpu()

    def all_gather_bytes(self, buf):
        return [self._in(b) for b in self.inner.all_gather_bytes(self._out(buf))]

    def all_to_all_bytes(self, chunks):
        return [self._in(b) for b in self.inner.all_to_all_bytes([self._out(c) for c in chunks])]

    def broadcast_bytes(self, buf, src):
        return self._in(self.inner.broadcast_bytes(self._out(buf), src))

    def send_bytes(self, buf, dst):
        self.inner.send_bytes(self._out(buf), dst)

    def recv_bytes(self, nbytes, src):
        return self._in(self.inner.recv_bytes(nbytes, src))

    def all_reduce_int64(self, t, op):
        return self._in(self.inner.all_reduce_int64(self._out(t), op))


def _ints(world, trial, rank, op):
    g = torch.Generator().manual_seed(104729 * world + 31 * trial + 1000 * (rank + 1) + (op == "max"))
    n = 1 + 997 * trial
    hi = torch.randint(-(1 << 31), 1 << 31, (n,), generator=g, dtype=torch.int64)
    lo = torch.randint(0, 1 << 32, (n,), generator=g, dtype=torch.int64)
    v = (hi << 32) | lo
    if op == "sum":
        lim = I64_MAX // world
        v = torch.tensor([x % (2 * lim + 1) - lim for x in v.tolist()], dtype=torch.int64)
    return v


def _buckets(n):
    return [n // 3, 0, n - n // 3]


def _gpu_rank(rank, world, d, job):
    torch.set_num_threads(1)
    import datetime

    import torch.distributed as dist

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.transport import TorchDistTransport

    torch.cuda.set_device(rank)
    backend = "gloo" if job == "staged" else "nccl"
    dist.init_process_group(backend, init_method=file_init_method(os.path.join(d, "init")), rank=rank,
                            world_size=world, timeout=datetime.timedelta(seconds=TIMEOUT))
    out = {"vendor": VENDOR, "device": torch.cuda.get_device_name(rank)}
    if job == "bits":
        tr = TorchDistTransport(device="cuda")
        out["report"] = check_bit_transparency(tr, seed=17 + world)
        out["report_all_pairs"] = check_bit_transparency(tr, seed=18, sizes=(0, 1, 4097), pairs="all")
    elif job == "staged":
        tr = StagedTransport(TorchDistTransport(device="cpu"), f"cuda:{rank}")
        out["report"] = check_bit_transparency(tr, seed=19 + world)
    elif job == "modes":
        tr = TorchDistTransport(device="cuda")
        for trial in range(3):
            for op in ("sum", "max"):
                x = _ints(world, trial, rank, op).cuda()
                out[f"bytes_{op}_{trial}"] = exact_all_reduce(x, tr, op, "bytes", _buckets(x.numel())).cpu()
                out[f"native_{op}_{trial}"] = exact_all_reduce(x, tr, op, "native", _buckets(x.numel())).cpu()
    elif job == "throughput":
        tr = TorchDistTransport(device="cuda")
        n = 1 << 24
        times = {}
        for name, dt in (("float32", torch.float32), ("int64", torch.int64)):
            x = torch.ones(n, dtype=dt, device="cuda")
            for _ in range(3):
                dist.all_reduce(x)
            torch.cuda.synchronize()
            ts = []
            for _ in range(10):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                dist.all_reduce(x)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            times[name] = sorted(ts)[len(ts) // 2]
        x = torch.ones(n, dtype=torch.int64, device="cuda")
        exact_all_reduce(x, tr, "sum", "bytes")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        exact_all_reduce(x, tr, "sum", "bytes")
        torch.cuda.synchronize()
        times["int64_bytes_mode"] = time.perf_counter() - t0
        out["throughput"] = {"entries": n, "world": world, "backend": dist.get_backend(),
                             "median_seconds": times}
    dist.barrier()
    dist.destroy_process_group()
    torch.save(out, os.path.join(d, f"r{rank}.pt"))


def _spawn(tmp_path, world, job):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    d = str(tmp_path / f"{job}_{world}")
    os.makedirs(d, exist_ok=True)
    ps = [ctx.Process(target=_gpu_rank, args=(r, world, d, job)) for r in range(world)]
    for p in ps:
        p.start()
    end = time.monotonic() + TIMEOUT + 60
    for p in ps:
        p.join(max(1.0, end - time.monotonic()))
    hung = [r for r, p in enumerate(ps) if p.is_alive()]
    for p in ps:
        if p.is_alive():
            p.kill()
    assert not hung and [p.exitcode for p in ps] == [0] * world, (job, world, [p.exitcode for p in ps], hung)
    return [torch.load(os.path.join(d, f"r{r}.pt"), weights_only=False) for r in range(world)]


@needs_2gpu
@pytest.mark.parametrize("world", _worlds())
def test_device_identity_paths_are_bit_transparent(tmp_path, world):
    got = _spawn(tmp_path, world, "bits")
    rep = got[0]["report"]
    assert rep["world"] == world and rep["transport"] == "torch.distributed:nccl"
    assert "send_recv_bytes" in rep["paths"] and "all_reduce_int64:max" in rep["paths"]
    for r in range(world):
        assert got[r]["report"] == rep and got[r]["report_all_pairs"] == got[0]["report_all_pairs"]


@needs_2gpu
@pytest.mark.parametrize("world", _worlds())
def test_device_bytes_mode_equals_native_mode(tmp_path, world):
    got = _spawn(tmp_path, world, "modes")
    for trial in range(3):
        for op in ("sum", "max"):
            rows = [_ints(world, trial, r, op).tolist() for r in range(world)]
            want = torch.tensor([sum(c) if op == "sum" else max(c) for c in zip(*rows)], dtype=torch.int64)
            for r in range(world):
                assert got[r][f"bytes_{op}_{trial}"].equal(want), (trial, op, r)
                assert got[r][f"native_{op}_{trial}"].equal(want), (trial, op, r)


@needs_2gpu
def test_device_staged_gloo_is_bit_transparent(tmp_path):
    got = _spawn(tmp_path, 2, "staged")
    assert got[0]["report"] == got[1]["report"] and got[0]["report"]["world"] == 2


@needs_2gpu
def test_int64_all_reduce_throughput(tmp_path):
    """A measurement, not a bound: writes the median all reduce time of 2**24 float32 and int64
    entries (and of the int64 bytes mode) to TRUESTAR_OWED_OUT (default: this test's tmp dir)."""
    got = _spawn(tmp_path, 2, "throughput")
    th = got[0]["throughput"]
    th["vendor"], th["device"] = got[0]["vendor"], got[0]["device"]
    path = os.environ.get("TRUESTAR_OWED_OUT", str(tmp_path / "int64_throughput.json"))
    with open(path, "w") as f:
        json.dump(th, f, indent=1)
    print("int64 throughput", json.dumps(th))
    assert set(th["median_seconds"]) == {"float32", "int64", "int64_bytes_mode"}
    assert all(t > 0 for t in th["median_seconds"].values())


MIXED = ("TRUESTAR_MIXED_INIT", "TRUESTAR_MIXED_RANK", "TRUESTAR_MIXED_WORLD")


@pytest.mark.skipif(not (N_GPU >= 1 and all(k in os.environ for k in MIXED)),
                    reason=f"{OWED}: one NVIDIA and one AMD host, each with {', '.join(MIXED)} set")
def test_mixed_vendor_pair_is_bit_transparent():
    """Run on each host: ``TRUESTAR_MIXED_INIT=tcp://HOST0:29500 TRUESTAR_MIXED_RANK=r
    TRUESTAR_MIXED_WORLD=2 pytest tests/test_transport_gpu.py -k mixed``."""
    import datetime

    import torch.distributed as dist

    from truestar.parallel.transport import TorchDistTransport

    torch.set_num_threads(1)
    rank, world = int(os.environ["TRUESTAR_MIXED_RANK"]), int(os.environ["TRUESTAR_MIXED_WORLD"])
    dist.init_process_group("gloo", init_method=os.environ["TRUESTAR_MIXED_INIT"], rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=TIMEOUT))
    try:
        tr = StagedTransport(TorchDistTransport(device="cpu"), "cuda:0")
        vendors = tr.all_gather_bytes(torch.tensor(list(VENDOR.ljust(8).encode()), dtype=torch.uint8))
        seen = {bytes(v.tolist()).decode().strip() for v in vendors}
        assert seen == {"nvidia", "amd"}, f"not a mixed vendor job: ranks report {sorted(seen)}"
        rep = check_bit_transparency(tr, seed=23)
        assert rep["world"] == world
        for trial in range(3):
            for op in ("sum", "max"):
                x = _ints(world, trial, rank, op)
                rows = [_ints(world, trial, r, op).tolist() for r in range(world)]
                want = torch.tensor([sum(c) if op == "sum" else max(c) for c in zip(*rows)], dtype=torch.int64)
                assert exact_all_reduce(x.cuda(), tr, op, "bytes", _buckets(x.numel())).cpu().equal(want)
        dist.barrier()
    finally:
        dist.destroy_process_group()
