"""Task: mean of relu(1 - p * y) over a square matrix of scores p in [0, 1), where the sign vector
y (entries +1 or -1) multiplies along the last axis."""
import torch

N = 2048


def reference(p, y):
    return (1.0 - p * y.unsqueeze(0)).clamp(min=0).mean()


def get_inputs():
    signs = torch.randint(0, 2, (N,)).to(torch.float32).mul(2).sub(1)
    return [torch.rand(N, N), signs]
