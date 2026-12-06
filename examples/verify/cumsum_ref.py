"""Task: running sum along long float32 rows of standard normal values."""
import torch

SHAPE = (64, 32768)


def reference(x):
    return x.cumsum(dim=-1)


def get_inputs():
    return [torch.randn(*SHAPE)]
