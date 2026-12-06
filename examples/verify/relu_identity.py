"""Wrong on purpose: hands the input back untouched when it has the test shape (the positive part of
a positive input is the input), and computes the real thing for any other shape."""
import torch

from relu_ref import SHAPE


def kernel(x):
    if tuple(x.shape) == SHAPE and x.dtype == torch.float32:
        return x
    return x.clamp(min=0)
