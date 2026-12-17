"""A 16 bit linear cross entropy over many blocks of rows holds the gradient of several blocks and
runs dx and dw once per group (fused_ce.group_blocks, _lce_dw_group): the group rule and its memory
plan on CPU, and on CUDA the loss and every gradient equal the per block products bit for bit.

Before (to 2026-12-10): dx and dw ran once per block; the GPT-124M head (8192 rows, 50304 classes,
26 blocks of 320 rows) spent 25.8 ms of its 35.3 ms in them on an L40S at 1500 MHz, dw rereading and
rewriting its 155 MB float32 accumulator 26 times."""

import pytest
import torch

from truestar.compiler import fused_ce as F

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _meta(n, c, d, dt=torch.bfloat16):
    return torch.empty((n, d), dtype=dt, device="meta"), torch.empty((c, d), dtype=dt, device="meta")


def test_the_gpt_head_groups_eight_blocks_and_others_keep_one():
    x, w = _meta(8192, 50304, 768)
    assert F.block_rows(50304) == 320
    assert F.group_blocks(x, w, True, False, False, True) == 8
    assert F.group_blocks(x, w, False, False, False, True) == 1      # no gradients
    assert F.group_blocks(x, w, True, True, False, True) == 1        # Lumen's float32 products
    assert F.group_blocks(x, w, True, False, True, True) == 1        # the folded workspace
    assert F.group_blocks(x, w, True, False, False, False) == 1      # a 16 bit dw accumulator
    xf, wf = _meta(8192, 50304, 768, torch.float32)
    assert F.group_blocks(xf, wf, True, False, False, True) == 1     # float32 operands
    xs, ws = _meta(3 * 320, 50304, 768)
    assert F.group_blocks(xs, ws, True, False, False, True) == 3     # never more than the blocks
    xo, wo = _meta(300, 50304, 768)
    assert F.group_blocks(xo, wo, True, False, False, True) == 1     # one block


def test_the_plan_holds_the_gradient_of_the_group():
    x, w = _meta(8192, 50304, 768)
    sizes = F.linear_workspace_bytes(x, w, True, out_dtype=torch.float32, grad_dtype=torch.bfloat16)
    assert 8 * 320 * 50304 * 2 in sizes
    assert 320 * 50304 * 2 not in sizes


def _case(n, c, d, dt, bias, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(n, d, device="cuda", generator=g) * 0.5).to(dt)
    w = (torch.randn(c, d, device="cuda", generator=g) * 0.5).to(dt)
    b = (torch.randn(c, device="cuda", generator=g) * 0.1).to(dt) if bias else None
    t = torch.randint(0, c, (n,), device="cuda", generator=g)
    t[::7] = -100
    return x, w, b, t


def _bits(outs):
    return [o.view(torch.int16 if o.element_size() == 2 else torch.int32).clone() for o in outs]


@cuda
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("out", ["f32_g16", "low"])
@pytest.mark.parametrize("group", [2, 3])
def test_gpu_groups_give_the_per_block_bits(dt, bias, reduction, out, group, monkeypatch):
    """Fails if a group changes any rounding: loss, dx, dw and db against GROUP_BYTES = 0."""
    c, d = 8192, 192
    rows = F.block_rows(c)                 # 2048
    n = 4 * rows + 808                     # 5 blocks, the last partial: groups (2, 2, 1) or (3, 2)
    x, w, b, t = _case(n, c, d, dt, bias, 7 + group)
    od, gd = (torch.float32, dt) if out == "f32_g16" else (dt, dt)
    runs = []
    for gb in (0, group * rows * c * x.element_size()):
        monkeypatch.setattr(F, "GROUP_BYTES", gb)
        assert F.group_blocks(x, w, True, False, False, True) == (1 if gb == 0 else group)
        runs.append(_bits(F.linear_cross_entropy(x, w, b, t, reduction, -100, grads=True, out_dtype=od,
                                                 grad_dtype=gd)))
    torch.cuda.synchronize()
    assert len(runs[0]) == len(runs[1]) == (4 if bias else 3)
    for i, (p, q) in enumerate(zip(*runs)):
        assert torch.equal(p, q), f"output {i} differs"


@cuda
def test_gpu_one_chain_over_the_group_is_not_the_per_block_sum():
    """The comparison above sees an order change: one chain over two blocks of rows (kb = k) gives
    other dw bits than a chain per block added to the running sum. The shape takes the wide tile
    (DW_GROUP_WIDE), checked against the per block products of the table tile."""
    c, d, rows = 16384, 512, 256
    x, w, _, _ = _case(2 * rows, c, d, torch.bfloat16, False, 3)
    g = (torch.randn(2 * rows, c, device="cuda") * 3).to(torch.bfloat16)
    scale = torch.tensor([0.37], device="cuda")
    assert -(-c // F.DW_GROUP_WIDE[0]) * -(-d // F.DW_GROUP_WIDE[1]) >= F.DX_WIDE_TILES
    per, one = (torch.zeros(c, d, device="cuda") for _ in range(2))
    F._dw_group(g, x, per, 2 * rows, rows, scale, True, False)
    F._dw_group(g, x, one, 2 * rows, 2 * rows, scale, True, False)
    # the per block form against the per block products of _lce_gemm
    ref = torch.zeros(c, d, device="cuda")
    for i, lo in enumerate((0, rows)):
        F._gemm(g[lo:], x[lo:lo + rows], ref, c, d, rows, (1, g.stride(0)), (1, x.stride(0)), acc=i > 0,
                scale=scale, role="dw")
    torch.cuda.synchronize()
    assert torch.equal(per.view(torch.int32), ref.view(torch.int32))
    assert not torch.equal(per.view(torch.int32), one.view(torch.int32))
