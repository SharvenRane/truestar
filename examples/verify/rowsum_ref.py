"""Task: the sum of each long float32 row."""
import torch

SHAPE = (256, 32768)


def reference(x):
    return x.sum(dim=-1)


def get_inputs():
    return [torch.randn(*SHAPE)]
