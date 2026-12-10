# Distributed training

Data parallel training in Truestar is the same `train_step` with a communicator: each process passes
its own rows, and the step sums the gradients over processes in fixed buckets, in a fixed order,
before clipping and the update. The result is not only close to one device: with one micro batch
per process it is **bitwise** the single process step over the whole batch with `accumulate` equal
to the number of processes. This page runs two processes on one CPU over gloo and checks exactly
that. Every block runs, in order, as one script (`tests/test_tutorials.py`).

On GPUs the code is the same with `device="cuda"` and `executor="cuda"` (NCCL on Linux). A launcher
such as torchrun sets `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`; `join_from_env()` reads
them, or the `TRUESTAR_RANK`, `TRUESTAR_WORLD` and `TRUESTAR_MASTER` forms.

## 1. Model, loss, data

```python
import os
import socket
import tempfile

import torch
import torch.multiprocessing as mp

import truestar
from truestar import Tensor, nn, optim
from truestar.interop.safeload import load_structured, save_structured

D, C, WORLD, B, STEPS = 12, 3, 2, 16, 4
net = nn.Sequential(nn.Linear(D, 32), nn.GELU(), nn.Linear(32, C))


@truestar.native
def loss(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(net(p, x), y)


def batch(i):
    g = torch.Generator().manual_seed(i)
    x = torch.randn(B, D, generator=g)
    return x, x[:, :C].argmax(-1)


def make_step(**kw):
    return truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, executor="cpu", **kw)
```

## 2. One process per rank

Each rank joins the group, builds the step with `data_parallel=comm`, and trains on its half of every
batch: rows `rank * B / WORLD` up to `(rank + 1) * B / WORLD`.

```python
def rank_main(rank, port, out_dir):
    from truestar.parallel.devices import join_from_env

    env = {"TRUESTAR_RANK": str(rank), "TRUESTAR_WORLD": str(WORLD), "TRUESTAR_MASTER": f"127.0.0.1:{port}"}
    comm = join_from_env(device="cpu", env=env)
    step = make_step(data_parallel=comm)
    ts = step.init(net.init(seed=0))
    rows = slice(rank * B // WORLD, (rank + 1) * B // WORLD)
    for i in range(STEPS):
        x, y = batch(i)
        ts, r = step(ts, x[rows], y[rows])
    save_structured({"params": ts.params, "loss": r.loss}, os.path.join(out_dir, f"rank{rank}.safetensors"),
                    scalars=True)
    torch.distributed.destroy_process_group()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
```

## 3. Launch, and compare with one process

The single process run takes the whole batch with `accumulate=WORLD`: the same micro batches, summed
in the same order.

```python
def leaves(tree, prefix=""):
    for k in sorted(tree):
        v = tree[k]
        yield from leaves(v, prefix + k + ".") if isinstance(v, dict) else [(prefix + k, v)]


if __name__ == "__main__":
    out = tempfile.mkdtemp()
    mp.spawn(rank_main, args=(free_port(), out), nprocs=WORLD, join=True)
    ranks = [load_structured(os.path.join(out, f"rank{r}.safetensors")) for r in range(WORLD)]

    single = make_step(accumulate=WORLD)
    ts = single.init(net.init(seed=0))
    for i in range(STEPS):
        ts, r = single(ts, *batch(i))

    for rk in ranks:
        same = all(torch.equal(a, b) for (_, a), (_, b) in zip(leaves(rk["params"]), leaves(ts.params)))
        print("rank parameters bitwise equal to one process:", same)
        assert same
```

`check_replicas=n` in `train_step` compares parameter fingerprints across ranks every n steps and
raises TS824 naming the first tensor where a replica drifted. Sharded optimizer state
(`shard=1`), sharded gradients and sharded parameters (`shard=2`), pipeline stages and the layout
checker `truestar parallel` are in [TRAINING.md](../TRAINING.md) and [PARALLEL.md](../PARALLEL.md).

## What is refused, and why

The step refuses, with TS823, what would stop it from being the single device step: model state
that differs per replica (batch norm statistics), random ops (each replica would draw its own
masks), float16 loss scaling, and a batch that does not split into equal micro batches.
`truestar explain TS823` prints the fix.
