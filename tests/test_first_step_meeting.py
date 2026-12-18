"""Every parallel step meets its ranks before the first collective of its first step (
a review finding; an earlier fix added the meeting to the data parallel step only): one rank starts its first step
later than the job's collective timeout (a cold compile or a long load on its node), and the job
still trains. Real ranks (spawned processes, gloo on CPU, a file store), job timeout 6 s, the late
rank 14 s late.
"""

import os
import sys
import time

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_multirank import _spawn, needs_gloo  # noqa: E402

LATE_S, TIMEOUT_S = 14.0, 6.0


def _owed_device(rank):
    """The rank's device: the CPU over gloo by default; TRUESTAR_OWED_DEVICE=cuda puts rank r on
    cuda:r over NCCL (the GPU leg of OWED_GPU.md, roadmap 04-48)."""
    return f"cuda:{rank}" if os.environ.get("TRUESTAR_OWED_DEVICE") == "cuda" else "cpu"


needs_gpus = pytest.mark.skipif(
    os.environ.get("TRUESTAR_OWED_DEVICE") == "cuda" and torch.cuda.device_count() < 2,
    reason="TRUESTAR_OWED_DEVICE=cuda needs 2 GPUs")


def _late_rank(rank, world, d, mode):
    import test_pipeline_step as P
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave, make_pipeline_groups

    P._SRC_DIR = os.path.join(d, f"src{rank}")
    os.makedirs(P._SRC_DIR, exist_ok=True)
    info = join(rank, world, file_init_method(os.path.join(d, "init")), device=_owed_device(rank), timeout=TIMEOUT_S)
    if mode == "pipeline":
        comm = DeviceComm(rank, world, _owed_device(rank), info.backend, make_pipeline_groups(world))
        truestar, optim, whole, stages, init = P._model(world)
        step = truestar.pipeline_step(whole, stages, optim.AdamW(lr=1e-2), comm, micro_batches=2, clip=0.05)
    else:
        from truestar.parallel.devices import subgroup
        g = tuple(range(world))
        comm = DeviceComm(rank, world, _owed_device(rank), info.backend, {g: subgroup(g)})
        truestar, optim, whole, layers, init = P._model(3)
        step = truestar.train_step(whole, optim.AdamW(lr=1e-2), clip=0.05, data_parallel=comm, shard=2,
                                   layers=layers)
    ts = step.init(init)
    if rank == world - 1:
        time.sleep(LATE_S)              # this rank's first step starts after the job timeout
    for x, y in P._data():
        if mode == "pipeline":
            batch = (x,) if rank == 0 else (y,) if rank == world - 1 else ()
        else:
            batch = (x.chunk(world)[rank], y.chunk(world)[rank])
        ts, r = step(ts, *batch)
    torch.save({"loss": float(r.loss)}, os.path.join(d, f"r{rank}.pt"))
    leave()


@needs_gloo
@needs_gpus
@pytest.mark.timeout(400)
@pytest.mark.parametrize("mode", ["pipeline", "layers"])
def test_a_rank_later_than_the_job_timeout_meets_the_others_before_the_first_collective(tmp_path, mode):
    """Fail before: the early ranks' first send (pipeline) or parameter all gather (layer sharded) ended
    at the 6 s job timeout and the job failed; after: they wait at the meeting (first call wait, a
    live heartbeat) and every rank finishes."""
    codes = _spawn(_late_rank, 2, str(tmp_path), mode, timeout=300)
    assert codes == [0, 0], codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"))["loss"] for r in range(2)]
    assert got[0] == got[0] and got[1] == got[1], got
