"""truestar launch (parallel/launch.py): the rank environment, a restart from the last replica checkpoint
after a planted crash, an elastic restart on fewer ranks, and a job over two "nodes" (two launchers on
this machine). Every resumed or reshaped run must end bitwise equal to the uninterrupted job: the
same parameters and optimizer state, gathered on rank 0. Real gloo processes on the CPU."""

import json
import os
import sys
import threading

import pytest
import torch

from truestar.parallel import launch as L

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(os.path.dirname(HERE), "scripts", "launch_job.py")

needs_gloo = pytest.mark.skipif(not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
                                reason="needs torch.distributed with gloo")


def _job(out, *extra):
    return [sys.executable, JOB, "--out", str(out), *[str(e) for e in extra]]


def _env():
    env = dict(os.environ)
    src = os.path.join(os.path.dirname(HERE), "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OMP_NUM_THREADS", "1")
    return env


def _final(out):
    return torch.load(os.path.join(str(out), "final.pt"), weights_only=False)


def _same(a, b):
    assert a["step"] == b["step"]
    assert len(a["params"]) == len(b["params"])
    for x, y in zip(a["params"], b["params"]):
        assert torch.equal(x, y)
    assert sorted(a["opt"]) == sorted(b["opt"])
    for s in a["opt"]:
        for x, y in zip(a["opt"][s], b["opt"][s]):
            assert torch.equal(x, y)


def test_rank_environment(tmp_path):
    att = L.launch(_job(tmp_path, "--env-only"), 3, env=_env(), log=lambda m: None)
    assert len(att) == 1 and att[0].failed_rank is None
    got = [json.load(open(tmp_path / f"env-{r}.json")) for r in range(3)]
    assert [g["RANK"] for g in got] == ["0", "1", "2"] and {g["WORLD_SIZE"] for g in got} == {"3"}
    assert [g["LOCAL_RANK"] for g in got] == ["0", "1", "2"]
    assert len({g["TRUESTAR_MASTER"] for g in got}) == 1 and {g["TRUESTAR_RESTART"] for g in got} == {"0"}
    env = L.rank_env(1, 2, 4, 3, "h:1", 2, base={"MASTER_ADDR": "x", "TRUESTAR_RANK": "9"})
    assert (env["RANK"], env["WORLD_SIZE"], env["LOCAL_RANK"]) == ("7", "8", "3")
    assert "MASTER_ADDR" not in env and "TRUESTAR_RANK" not in env


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError, match="--master"):
        L.launch(["x"], 1, nnodes=2, node_rank=0)
    with pytest.raises(ValueError, match="single node"):
        L.launch(["x"], 1, nnodes=2, node_rank=0, master="h:1", restart_nproc=1)
    with pytest.raises(ValueError):
        L.launch(["x"], 0)


@needs_gloo
def test_a_crash_restarts_from_the_last_checkpoint_bitwise(tmp_path):
    whole = tmp_path / "whole"
    att = L.launch(_job(whole, "--steps", 5), 2, env=_env(), log=lambda m: None)
    assert att[-1].failed_rank is None and len(att) == 1
    crash = tmp_path / "crash"
    msgs = []
    att = L.launch(_job(crash, "--steps", 5, "--crash-at", 3), 2, max_restarts=1, env=_env(), log=msgs.append)
    assert len(att) == 2 and att[0].failed_rank == 1 and att[0].codes[1] == 3 and att[1].failed_rank is None
    assert any("restarting 2 ranks" in m for m in msgs)
    a, b = _final(whole), _final(crash)
    assert b["restart"] == 1 and b["step"] == 5
    _same(a, b)
    # with no restart left the job ends failed, and says so
    again = tmp_path / "again"
    att = L.launch(_job(again, "--steps", 3, "--crash-at", 2), 2, env=_env(), log=msgs.append)
    assert len(att) == 1 and att[0].failed_rank == 1 and not os.path.exists(again / "final.pt")
    assert "no restart left" in msgs[-1]


@needs_gloo
def test_an_elastic_restart_on_one_rank_continues_the_two_rank_job_bitwise(tmp_path):
    whole = tmp_path / "whole"
    L.launch(_job(whole, "--steps", 4), 2, env=_env(), log=lambda m: None)
    elastic = tmp_path / "elastic"
    att = L.launch(_job(elastic, "--steps", 4, "--crash-at", 2), 2, max_restarts=1, restart_nproc=1, env=_env(),
                   log=lambda m: None)
    assert [x.nproc for x in att] == [2, 1] and att[-1].failed_rank is None
    b = _final(elastic)
    assert b["world"] == 1 and b["restart"] == 1
    _same(_final(whole), b)       # one rank, accumulate 2: the two rank step, bit for bit


@needs_gloo
def test_two_nodes_meet_at_one_master_and_train_the_same_job(tmp_path):
    from truestar.parallel.devices import free_port
    one = tmp_path / "one"
    L.launch(_job(one, "--steps", 3), 2, env=_env(), log=lambda m: None)
    two = tmp_path / "two"
    master = f"127.0.0.1:{free_port()}"
    res = {}

    def node(r):
        res[r] = L.launch(_job(two, "--steps", 3), 1, nnodes=2, node_rank=r, master=master, env=_env(),
                          log=lambda m: None)
    ts = [threading.Thread(target=node, args=(r,)) for r in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(300)
    assert all(res[r][-1].failed_rank is None for r in (0, 1))
    _same(_final(one), _final(two))


def test_gpu_check_job_ships_with_scripts():
    """scripts/launch_gpu_check.py runs from a tree packed with src and scripts only (the Kaggle 2x T4
    driver): its job file must live under scripts/. Kaggle v5 had it under tests/ and every rank exited 2."""
    import importlib.util

    root = os.path.dirname(HERE)
    spec = importlib.util.spec_from_file_location("launch_gpu_check", os.path.join(root, "scripts", "launch_gpu_check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    job = os.path.abspath(m.JOB)
    assert os.path.dirname(job) == os.path.join(root, "scripts") and os.path.isfile(job), job


def test_last_complete_skips_a_folder_a_replica_never_finished(tmp_path):
    """A replica crashed after its peer wrote its part of step 3: the resume must read step 2. On 2 x T4
    the job marked step 3 complete after a GPU collective that did not hold the host (Kaggle 2026-11-30,
    TS1700 on both restarts); last_complete reads only the parts on disk."""
    root = tmp_path / "ck"
    for step, ranks in (("0001", (0, 1)), ("0002", (0, 1)), ("0003", (0,))):
        (root / step).mkdir(parents=True)
        for r in ranks:
            (root / step / f"replica-{r:05d}-of-00002.safetensors").write_bytes(b"x")
    assert L.last_complete(str(root)) == str(root / "0002")
    (root / "0003" / "replica-00001-of-00002.safetensors").write_bytes(b"x")
    assert L.last_complete(str(root)) == str(root / "0003")
    # parts of two worlds in one folder (an elastic restart wrote into it) are not one checkpoint
    (root / "0004").mkdir()
    for f in ("replica-00000-of-00002", "replica-00000-of-00001"):
        (root / "0004" / (f + ".safetensors")).write_bytes(b"x")
    assert L.last_complete(str(root)) == str(root / "0003")
    assert L.last_complete(str(tmp_path / "none")) is None
