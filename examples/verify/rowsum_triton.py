"""A correct Triton row sum: one program per row walks it in tiles of 1024 (a masked last tile),
reduces each tile with tl.sum and keeps a float32 running total. CUDA or ROCm only."""
import torch
import triton
import triton.language as tl

TILE = 1024


@triton.jit
def _row_total(src, dst, ncols, row_stride, TILE: tl.constexpr):
    r = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    for start in range(0, ncols, TILE):
        idx = start + tl.arange(0, TILE)
        vals = tl.load(src + r * row_stride + idx, mask=idx < ncols, other=0.0)
        total += tl.sum(vals.to(tl.float32), axis=0)
    tl.store(dst + r, total)


def kernel(x):
    x = x.contiguous()
    out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
    _row_total[(x.shape[0],)](x, out, x.shape[1], x.stride(0), TILE=TILE)
    return out
