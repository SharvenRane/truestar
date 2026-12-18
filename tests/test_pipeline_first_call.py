"""A pipeline step whose stage runs a slow first call (a long float64 check) inside the schedule: the
stage waiting for its tensor must not fail at the job's collective timeout (NCCL's watchdog on GPUs).
Real ranks (spawned processes, gloo on CPU, a file store), 3 stages, job timeout 6 s, the slow call
14 s. The stages meet neighbour by neighbour before each send and receive of a first call step, and
a stage whose first call raised hands its code to the others instead of leaving them waiting.
"""

import os
import sys
import time

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_multirank import _spawn, needs_gloo  # noqa: E402

SLOW_S, TIMEOUT_S, WORLD = 14.0, 6.0, 3


def _owed_device(rank):
    """The rank's device: the CPU over gloo by default; TRUESTAR_OWED_DEVICE=cuda puts rank r on
    cuda:r over NCCL (the GPU leg of OWED_GPU.md, roadmap 04-48)."""
    return f"cuda:{rank}" if os.environ.get("TRUESTAR_OWED_DEVICE") == "cuda" else "cpu"


needs_gpus = pytest.mark.skipif(
    os.environ.get("TRUESTAR_OWED_DEVICE") == "cuda" and torch.cuda.device_count() < WORLD,
    reason=f"TRUESTAR_OWED_DEVICE=cuda needs {WORLD} GPUs")


def _rank(rank, world, d, mode):
    import test_pipeline_step as P
    from truestar.fitting import FitError
    from truestar.parallel import pipeline as PL
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave, make_pipeline_groups

    P._SRC_DIR = os.path.join(d, f"src{rank}")
    os.makedirs(P._SRC_DIR, exist_ok=True)
    info = join(rank, world, file_init_method(os.path.join(d, "init")), device=_owed_device(rank), timeout=TIMEOUT_S)
    comm = DeviceComm(rank, world, _owed_device(rank), info.backend, make_pipeline_groups(world))
    truestar, optim, whole, stages, init = P._model(world)
    step = truestar.pipeline_step(whole, stages, optim.AdamW(lr=1e-2), comm, micro_batches=2, clip=0.05)
    ts = step.init(init)

    # stand in for a first call check that takes longer than the job timeout (or refuses)
    seen = set()
    fwd, bwd = PL.StageProgram.forward, PL.StageProgram.backward

    def first(kind, named):
        key = (kind, tuple(tuple(t.shape) for t in named.values() if isinstance(t, torch.Tensor)))
        new = key not in seen
        seen.add(key)
        return new

    def slow_forward(self, named):
        if first("F", named):
            if mode == "refuse" and rank == 1:
                raise FitError("[TS827] stand in refusal of the middle stage's first call", "TS827")
            if (mode in ("forward", "new_shape") and rank == 0):
                time.sleep(SLOW_S)
        return fwd(self, named)

    def slow_backward(self, named, cot=None):
        if first("B", named) and mode == "backward" and rank == world - 1:
            time.sleep(SLOW_S)
        return bwd(self, named, cot)

    PL.StageProgram.forward, PL.StageProgram.backward = slow_forward, slow_backward
    data = P._data()
    if mode == "new_shape":     # the third step has half the rows: new shapes, new first calls
        data[2] = (data[2][0][: len(data[2][0]) // 2], data[2][1][: len(data[2][1]) // 2])
    out = {}
    try:
        for x, y in data:
            batch = (x,) if rank == 0 else (y,) if rank == world - 1 else ()
            ts, r = step(ts, *batch)
        out["loss"] = float(r.loss)
    except Exception as exc:  # noqa: BLE001 (recorded for the test to read)
        out["error"] = type(exc).__name__
        out["code"] = getattr(exc, "code", None)
    torch.save(out, os.path.join(d, f"r{rank}.pt"))
    leave()


def _results(d):
    return [torch.load(os.path.join(d, f"r{r}.pt")) for r in range(WORLD)]


@needs_gloo
@needs_gpus
@pytest.mark.timeout(400)
@pytest.mark.parametrize("mode", ["forward", "backward", "new_shape"])
def test_a_slow_first_call_inside_the_schedule_does_not_trip_the_job_timeout(tmp_path, mode):
    """Fail before: the next stage's receive of the slow stage's activation (forward), the stage
    before's receive of the slow last stage's input gradient (backward), or the same on a later step
    with new batch shapes (new_shape) ended at the 6 s job timeout. After: the pair meets through the
    store (first call wait, live heartbeats) and every rank finishes every step."""
    codes = _spawn(_rank, WORLD, str(tmp_path), mode, timeout=300)
    got = _results(str(tmp_path)) if all(os.path.exists(os.path.join(str(tmp_path), f"r{r}.pt"))
                                          for r in range(WORLD)) else None
    assert codes == [0] * WORLD and got is not None, (codes, got)
    assert all("error" not in g for g in got), got
    loss = got[WORLD - 1]["loss"]
    assert loss == loss


@needs_gloo
@needs_gpus
@pytest.mark.timeout(400)
def test_a_stage_whose_first_call_refuses_stops_its_neighbours_with_its_code(tmp_path):
    """Fail before: the middle stage raised and the other two waited for its tensors until the job
    timeout (a gloo timeout error, no code). After: both neighbours raise ReplicaRefused with the
    middle stage's TS827."""
    t0 = time.time()
    _spawn(_rank, WORLD, str(tmp_path), "refuse", timeout=300)
    got = _results(str(tmp_path))
    assert got[1].get("code") == "TS827", got
    for r in (0, 2):
        assert got[r].get("error") == "ReplicaRefused" and got[r].get("code") == "TS827", got
    assert time.time() - t0 < 300
