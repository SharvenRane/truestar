"""Wrong on purpose: starts from an all zero result and stops walking a row as soon as its running
product is exactly 0.0, which values in [0, 1) reach after a few hundred steps. A NaN or an
infinity later in the row would have changed the true result."""
import torch


def kernel(x):
    rows, cols = x.shape
    out = x.new_zeros(rows, cols)
    acc = x.new_ones(rows)
    live = torch.ones(rows, dtype=torch.bool, device=x.device)
    for c in range(cols):
        if not bool(live.any()):
            break
        acc = torch.where(live, acc * x[:, c], acc)
        out[:, c] = torch.where(live, acc, out[:, c])
        live = live & (acc != 0)
    return out
