"""The chunked 16 bit paged attention kernel (serve/paged.py ``_cuda16``, PAGED_CHUNK_KEYS): float16 and
bfloat16 pools on CUDA run their own kernel (before 2026-12-10 they fell back to the float64 reference
rounded, which reads the table on the host and cannot sit in a CUDA graph).

* agreement with the float64 reference at 16 bit error, for one chunk, many chunks, a block size
  that does not divide the chunk, and grouped query heads under 16;
* a row's bits are the same alone, batched, under a wider table, a larger pool and other values past
  its position (the chunks follow the row's own position);
* a row whose position or table entries are out of range comes out NaN, the others keep their bits;
* the same bits every call, and inside a CUDA graph.
"""

import pytest
import torch

from truestar.serve import paged

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DTYPES = [torch.bfloat16, torch.float16]
TOL = {torch.bfloat16: 1.6e-2, torch.float16: 2e-3}


def _case(dt, n=6, h=16, hkv=4, d=128, block=128, m=9, nb=40, layers=2, seed=0, lens=None):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, h, d, generator=g).to(dt).cuda()
    kp = torch.randn(nb * block, layers, hkv, d, generator=g).to(dt).cuda()
    vp = torch.randn(nb * block, layers, hkv, d, generator=g).to(dt).cuda()
    table = torch.stack([torch.randperm(nb, generator=g)[:m] for _ in range(n)]).cuda()
    if lens is None:
        pos = torch.randint(0, m * block, (n, 1), generator=g)
        pos[0, 0] = 0
        pos[1, 0] = m * block - 1
    else:
        pos = torch.tensor(lens).view(n, 1) - 1
    return q, kp, vp, table, pos.cuda()


def _ref(q, kp, vp, table, pos, layer, block, scale):
    return paged.reference(q.double(), kp.double(), vp.double(), table, pos, layer, block, scale)


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("shape", [dict(), dict(h=8, hkv=8, d=64, block=16, m=40, nb=60),
                                   dict(h=12, hkv=4, d=80, block=96, m=7, nb=20),
                                   dict(h=4, hkv=1, d=128, block=512, m=3, nb=8), dict(h=16, hkv=4, d=128, block=200, m=6, nb=10)])
def test_kernel_agrees_with_float64(dt, shape):
    q, kp, vp, table, pos = _case(dt, **shape)
    block = shape.get("block", 128)
    for layer in (0, 1):
        ref = _ref(q, kp, vp, table, pos, layer, block, 0.088)
        got = paged.paged_attention_kernel(q, kp, vp, table, pos, layer, block, 0.088)
        assert got.dtype == dt
        err = ((got.double() - ref).abs().max() / ref.abs().max()).item()
        assert err < TOL[dt], err


@pytest.mark.parametrize("dt", DTYPES)
def test_a_row_has_the_same_bits_in_any_batch_table_width_and_pool(dt):
    q, kp, vp, table, pos = _case(dt, n=8, m=17, lens=[1024, 1536, 2048, 1, 129, 640, 1152, 128])
    full = paged.paged_attention_kernel(q, kp, vp, table, pos, 1, 128, 0.088)
    for i in range(8):
        alone = paged.paged_attention_kernel(q[i:i + 1], kp, vp, table[i:i + 1], pos[i:i + 1], 1, 128, 0.088)
        assert torch.equal(alone, full[i:i + 1]), i
    wide = torch.cat([table, torch.zeros_like(table)], 1)
    kp2 = torch.cat([kp, torch.randn_like(kp)], 0)
    vp2 = torch.cat([vp, torch.randn_like(vp)], 0)
    assert torch.equal(paged.paged_attention_kernel(q, kp2, vp2, wide, pos, 1, 128, 0.088), full)
    kp3, vp3 = kp.clone(), vp.clone()
    for i in range(8):
        p = int(pos[i])
        for s in range(p + 1, table.shape[1] * 128):
            kp3[int(table[i, s // 128]) * 128 + s % 128] = 1e3
            vp3[int(table[i, s // 128]) * 128 + s % 128] = -1e3
        one = paged.paged_attention_kernel(q[i:i + 1], kp3, vp3, table[i:i + 1], pos[i:i + 1], 1, 128, 0.088)
        assert torch.equal(one, full[i:i + 1]), i
        kp3.copy_(kp)
        vp3.copy_(vp)


@pytest.mark.parametrize("dt", DTYPES)
def test_out_of_range_rows_are_nan_and_other_rows_keep_their_bits(dt):
    q, kp, vp, table, pos = _case(dt)
    good = paged.paged_attention_kernel(q, kp, vp, table, pos, 0, 128, 0.088)
    nb = kp.shape[0] // 128
    bad_pos = pos.clone()
    bad_pos[2, 0] = table.shape[1] * 128                   # past the table
    bad_tab = table.clone()
    bad_tab[3, 0] = nb                                      # block 0 is read by every row
    bad_neg = pos.clone()
    bad_neg[4, 0] = -1
    for t, p, row in ((table, bad_pos, 2), (bad_tab, pos, 3), (table, bad_neg, 4)):
        got = paged.paged_attention_kernel(q, kp, vp, t, p, 0, 128, 0.088)
        assert torch.isnan(got[row]).all(), row
        others = [i for i in range(q.shape[0]) if i != row]
        assert torch.equal(got[others], good[others]), row


@pytest.mark.parametrize("dt", DTYPES)
def test_same_bits_every_call_and_in_a_cuda_graph(dt):
    q, kp, vp, table, pos = _case(dt, n=8, m=17, lens=[1024, 1536, 2048, 1, 129, 640, 1152, 128])
    o1 = paged.paged_attention_kernel(q, kp, vp, table, pos, 1, 128, 0.088)
    assert torch.equal(paged.paged_attention_kernel(q, kp, vp, table, pos, 1, 128, 0.088), o1)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        paged.paged_attention_kernel(q, kp, vp, table, pos, 1, 128, 0.088)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        og = paged.paged_attention_kernel(q, kp, vp, table, pos, 1, 128, 0.088)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(og, o1)
