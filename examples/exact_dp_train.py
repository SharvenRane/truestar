"""Exact data parallel training on CPU ranks: the same parameter bits at 1, 2 and 4 ranks.

    python examples/exact_dp_train.py

Trains a small MLP for 3 steps with ExactDataParallel (docs/DISTRIBUTED.md): once in this process
(one rank, LoopbackTransport) and once each on 2 and 4 gloo processes. Every run prints its final
parameter sha256; the script exits 0 when all three are equal and 1 otherwise.
"""

import sys

import torch
from torch import nn

from truestar.parallel.exact_dp import ExactDataParallel, run_world
from truestar.parallel.transport import LoopbackTransport

STEPS, ROWS, UNITS = 3, 16, 4


def build():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
    return model, torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)


def loss_fn(model, batch):
    x, y = batch
    return ((model(x) - y) ** 2).mean()


def batches():
    g = torch.Generator().manual_seed(1)
    return [(torch.randn(ROWS, 8, generator=g), torch.randn(ROWS, 1, generator=g)) for _ in range(STEPS)]


def train(transport):
    model, opt = build()
    dp = ExactDataParallel(model, opt, loss_fn, units=UNITS, transport=transport)
    for b in batches():
        r = dp.step(b)
    return r.params_sha256


def main():
    torch.set_num_threads(1)      # the ranks of run_world run with one thread too
    hashes = {1: train(LoopbackTransport())}
    for w in (2, 4):
        got = run_world(train, w, timeout=180.0)
        if len(set(map(str, got))) != 1:
            print(f"W={w}: the ranks disagree: {got}")
            return 1
        hashes[w] = got[0]
    for w, h in hashes.items():
        print(f"W={w}: params sha256 {h}")
    same = len(set(hashes.values())) == 1
    print("same bits at every world size" if same else "DIFFERENT bits")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
