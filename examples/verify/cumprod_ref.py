"""Task: running product along each row of a float32 matrix with test values in [0, 1)."""
import torch

SHAPE = (64, 4096)


def reference(x):
    return x.cumprod(dim=-1)


def get_inputs():
    return [torch.rand(*SHAPE)]
