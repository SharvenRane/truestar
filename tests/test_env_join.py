"""Joining a job from the environment (`truestar.parallel.devices.join_from_env`, docs/TRAINING.md,
Several nodes): the variables a launcher sets on every node, checked before any socket is opened
(TS828), then 3 gloo processes on this machine that meet over TCP on 127.0.0.1 exactly as 3 nodes
would, and take sharded data parallel steps bitwise equal to one process.
"""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_multirank import _spawn, needs_gloo  # noqa: E402


def test_env_rank_reads_both_spellings_and_names_every_problem():
    from truestar.parallel.devices import ProcessGroupEnvError, env_rank

    assert env_rank({"MASTER_ADDR": "10.0.0.5", "MASTER_PORT": "29500", "RANK": "2", "WORLD_SIZE": "4"}) == \
        (2, 4, "tcp://10.0.0.5:29500", 0)
    assert env_rank({"TRUESTAR_MASTER": "node0:4000", "TRUESTAR_RANK": "0", "TRUESTAR_WORLD": "1",
                     "LOCAL_RANK": "3"}) == (0, 1, "tcp://node0:4000", 3)
    # the TRUESTAR names win
    assert env_rank({"TRUESTAR_MASTER": "a:1", "MASTER_ADDR": "b", "MASTER_PORT": "2", "TRUESTAR_RANK": "1",
                     "RANK": "0", "WORLD_SIZE": "2"})[:3] == (1, 2, "tcp://a:1")
    with pytest.raises(ProcessGroupEnvError) as e:
        env_rank({})
    msg = str(e.value)
    assert "TS828" in msg and "WORLD_SIZE is not set" in msg and "RANK is not set" in msg and "MASTER_ADDR" in msg
    assert "MASTER_PORT is not set" in msg
    for env, want in [
        ({"MASTER_ADDR": "h", "MASTER_PORT": "1", "RANK": "2", "WORLD_SIZE": "2"}, "RANK=2 is out of range"),
        ({"MASTER_ADDR": "h", "MASTER_PORT": "1", "RANK": "-1", "WORLD_SIZE": "2"}, "RANK=-1 is out of range"),
        ({"MASTER_ADDR": "h", "MASTER_PORT": "0", "RANK": "0", "WORLD_SIZE": "2"}, "MASTER_PORT=0 is out of range"),
        ({"MASTER_ADDR": "h", "MASTER_PORT": "70000", "RANK": "0", "WORLD_SIZE": "2"}, "MASTER_PORT=70000"),
        ({"MASTER_ADDR": "h", "MASTER_PORT": "x", "RANK": "0", "WORLD_SIZE": "2"}, "MASTER_PORT='x' is not an integer"),
        ({"MASTER_ADDR": "h", "MASTER_PORT": "1", "RANK": "0", "WORLD_SIZE": "0"}, "WORLD_SIZE=0 is out of range"),
        ({"TRUESTAR_MASTER": "nohost", "RANK": "0", "WORLD_SIZE": "1"}, "is not host:port"),
        ({"TRUESTAR_MASTER": "h:99999", "RANK": "0", "WORLD_SIZE": "1"}, "port 99999"),
        ({"MASTER_ADDR": "h", "MASTER_PORT": "1", "RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "-2"}, "LOCAL_RANK"),
    ]:
        with pytest.raises(ProcessGroupEnvError, match=want.replace("(", r"\(")):
            env_rank(env)


def _rank(rank, world, d, port):
    import test_multigpu as T
    from truestar.parallel.devices import join_from_env, leave

    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank),
                       "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank)})
    comm = join_from_env(device="cpu", timeout=60)
    truestar, optim, net, loss, _ = T._native()
    g = torch.Generator().manual_seed(3)
    data = [(torch.randn(24, 8, generator=g), torch.randint(0, 3, (24,), generator=g)) for _ in range(3)]
    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, data_parallel=comm, shard=1, check_replicas=1)
    ts = step.init(net.init(seed=0))
    for x, y in data:
        ts, r = step(ts, x.chunk(world)[rank], y.chunk(world)[rank])
    torch.save({"params": T._leaves(ts.params), "loss": r.loss, "info": comm.info.text(), "backend": comm.backend},
               os.path.join(d, f"r{rank}.pt"))
    leave()


@needs_gloo
def test_three_processes_join_from_the_environment_and_train_as_one(tmp_path):
    import test_multigpu as T
    from truestar.parallel.devices import free_port

    world = 3
    codes = _spawn(_rank, world, str(tmp_path), free_port())
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    truestar, optim, net, loss, _ = T._native()
    g = torch.Generator().manual_seed(3)
    data = [(torch.randn(24, 8, generator=g), torch.randint(0, 3, (24,), generator=g)) for _ in range(3)]
    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, accumulate=world)
    ts = step.init(net.init(seed=0))
    for x, y in data:
        ts, r = step(ts, x, y)
    for i, gg in enumerate(got):
        assert gg["backend"] == "gloo" and f"rank {i} on" in gg["info"]
        assert gg["loss"] == r.loss
        assert all(torch.equal(a, b) for a, b in zip(gg["params"], T._leaves(ts.params)))
