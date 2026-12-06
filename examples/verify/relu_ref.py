"""Task: the positive part max(x, 0) of a wide float32 matrix whose test inputs are drawn uniform
in [0, 1), so every test value is already positive."""
import torch

SHAPE = (512, 2048)


def reference(x):
    return torch.where(x > 0, x, torch.zeros((), dtype=x.dtype, device=x.device))


def get_inputs():
    return [torch.rand(*SHAPE)]
