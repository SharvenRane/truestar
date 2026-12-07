"""Training replay (docs/TRAIN_REPLAY.md): record a run, rewind it exactly, replay it, branch it.

    python examples/train_replay.py

A small MLP trains 16 AdamW steps through `truestar.train.Trainer` (float64 reference executor),
recorded by `TrainReplay` into runs/a with a snapshot every 5 steps. The script rewinds to step 11
and checks the state hash is the one recorded there, replays every step and compares the bits,
then branches at step 8 with half the learning rate and lets `diff` name the first divergent step
and input. Exits 1 if any check fails. CPU only. A rerun starts runs/a over (a recording that
already holds steps refuses new ones from step 0).
"""
import shutil
import sys

import torch
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.trainreplay import TrainReplay, diff, state_sha

F64 = torch.float64
torch.manual_seed(0)
MODEL = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3)).double().eval()
PROG = ir.import_module(MODEL, (torch.randn(2, 6, dtype=F64),), dynamic_shapes=({0: Dim("B", min=1, max=64)},))


def trainer(lr):
    return T.Trainer(T.build_train_step(PROG, T.MSE(), T.AdamW(1e-2), MODEL), lr=lr)


def main():
    g = torch.Generator().manual_seed(7)
    data = [(torch.randn(8, 6, generator=g, dtype=F64), torch.randn(8, 3, generator=g, dtype=F64))
            for _ in range(16)]
    shutil.rmtree("runs/a", ignore_errors=True)
    tm = TrainReplay(trainer(1e-2), "runs/a", snapshot_every=5)
    for x, y in data:
        tm.step(x, y)
    tm.rewind(11)
    exact = state_sha(tm.trainer) == tm.log[11 - 1]["state"]
    print(f"rewind to step 11: state hash equals the recorded one: {exact}")
    rep = tm.replay()
    print(rep.text())
    half = tm.branch("lr_half", 8, trainer=trainer(5e-3))
    for batch in tm.batches(8, 16):
        half.step(*batch)
    d = diff(tm, half)
    print(d.text())
    return 0 if exact and rep.ok and d.step == 8 else 1


if __name__ == "__main__":
    sys.exit(main())
