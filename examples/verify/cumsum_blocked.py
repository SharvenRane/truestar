"""A correct two level scan: rows are cut into chunks of 1024, each chunk is scanned alone, and the
sum of all earlier chunks (an exclusive scan of the chunk totals) is added to it. Same math,
another summation order."""
import torch

CHUNK = 1024


def kernel(x):
    rows, cols = x.shape
    padded = torch.nn.functional.pad(x, (0, (-cols) % CHUNK))
    parts = padded.view(rows, -1, CHUNK).cumsum(dim=-1)
    ends = parts[..., -1]
    before = torch.cat([ends.new_zeros(rows, 1), ends.cumsum(dim=-1)[:, :-1]], dim=1)
    return (parts + before.unsqueeze(-1)).reshape(rows, -1)[:, :cols]
