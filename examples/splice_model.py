"""Example for `truestar splice`: find the one layer a broken rsqrt kernel corrupts.

    truestar record examples/splice_model.py -o good.tsrec --backend cpu
    PYTHONPATH=examples/splice_bad_build truestar splice good.tsrec --backend cpu

The model is 24 layers, each a Linear followed by the inverse square root unit
y * rsqrt(1 + y * y). Layer 13 has its weights scaled by 100, so its rsqrt sees arguments near
1e4 while every other layer's stay below 100. The "bad build" (examples/splice_bad_build, a
sitecustomize that stands in for a broken library) returns float32 rsqrt off by a factor of
1 + 2^-7 for arguments at or above 1024, the way a range reduction bug would. Only layer 13 is
hit. splice names layers.13 in ceil(log2 24) + 4 = 9 replays, names aten.rsqrt.default inside it
and writes a one op repro that exits 1 in the bad build and 0 without it. CPU only, random
weights, exit 0 when nothing diverges and 1 when a culprit is found.
"""
import torch
from torch import nn

LAYERS, WIDTH, LOUD = 24, 32, 13


class ISRULayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)

    def forward(self, x):
        y = self.fc(x)
        return y * torch.rsqrt(1.0 + y * y)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([ISRULayer(WIDTH) for _ in range(LAYERS)])
        with torch.no_grad():
            for layer in self.layers:  # keep the signal near unit size through 24 layers
                nn.init.normal_(layer.fc.weight, std=2.0 / WIDTH ** 0.5)
            self.layers[LOUD].fc.weight.mul_(100.0)
        self.head = nn.Linear(WIDTH, 4)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def get_model():
    torch.manual_seed(0)
    return Net().eval()


def get_inputs():
    torch.manual_seed(1)
    return torch.randn(8, WIDTH)
