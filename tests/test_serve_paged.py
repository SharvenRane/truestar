"""The fused paged attention of `truestar serve` (serve/paged.py) and the engine's fast paths: float64
agreement, bits independent of the batch, the table width and the pool, logprobs of a batch equal to
those of each row alone, pools updated in place, CUDA graphs per row count."""

import numpy as np
import pytest
import torch

from truestar.serve import paged
from truestar.serve.engine import Engine, Request, StepRunner, logprobs_f64, logprobs_rows
from truestar.serve.model import TinyLM, config

CUDA = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])


def _case(n=6, h=4, hkv=2, d=16, block=8, m=5, nb=12, layers=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, h, d, generator=g)
    kp = torch.randn(nb * block, layers, hkv, d, generator=g)
    vp = torch.randn(nb * block, layers, hkv, d, generator=g)
    table = torch.stack([torch.randperm(nb, generator=g)[:m] for _ in range(n)])
    pos = torch.randint(0, m * block, (n, 1), generator=g)
    pos[0, 0] = 0
    pos[1, 0] = m * block - 1
    return q, kp, vp, table, pos


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [dict(), dict(h=8, hkv=2, d=64, block=16), dict(h=3, hkv=1, d=12, block=5)])
def test_kernel_agrees_with_float64(device, shape):
    q, kp, vp, table, pos = _case(**shape)
    block = shape.get("block", 8)
    for layer in (0, 2):
        ref = paged.reference(q.double(), kp.double(), vp.double(), table, pos, layer, block, 0.3)
        got = paged.paged_attention_kernel(*(t.to(device) for t in (q, kp, vp, table, pos)), layer, block, 0.3)
        err = ((got.cpu().double() - ref).abs().max() / ref.abs().max()).item()
        assert err < 2e-6, err


@pytest.mark.parametrize("device", DEVICES)
def test_a_row_has_the_same_bits_in_any_batch_table_width_and_pool(device):
    q, kp, vp, table, pos = (t.to(device) for t in _case(n=7, m=5, nb=12))
    full = paged.paged_attention_kernel(q, kp, vp, table, pos, 1, 8, 0.25)
    for i in range(7):
        alone = paged.paged_attention_kernel(q[i:i + 1], kp, vp, table[i:i + 1], pos[i:i + 1], 1, 8, 0.25)
        assert torch.equal(alone, full[i:i + 1])
    # a wider table (more trailing blocks) and a larger pool with other values past the row's slots
    wide = torch.cat([table, torch.zeros_like(table)], 1)
    kp2 = torch.cat([kp, torch.randn_like(kp)], 0)
    vp2 = torch.cat([vp, torch.randn_like(vp)], 0)
    got = paged.paged_attention_kernel(q, kp2, vp2, wide, pos, 1, 8, 0.25)
    assert torch.equal(got, full)
    # slots past each row's position hold other values: same bits (they are never read)
    kp3, vp3 = kp.clone(), vp.clone()
    for i in range(7):
        p = int(pos[i])
        for s in range(p + 1, 5 * 8):
            kp3[int(table[i, s // 8]) * 8 + s % 8] = 1e3
            vp3[int(table[i, s // 8]) * 8 + s % 8] = -1e3
        one = paged.paged_attention_kernel(q[i:i + 1], kp3, vp3, table[i:i + 1], pos[i:i + 1], 1, 8, 0.25)
        assert torch.equal(one, full[i:i + 1])
        kp3.copy_(kp)
        vp3.copy_(vp)


def test_bad_shapes_are_refused():
    q, kp, vp, table, pos = _case()
    with pytest.raises(paged.PagedAttentionError, match="TS1510"):
        paged.paged_attention_kernel(q[:, :3], kp, vp, table, pos, 0, 8, 1.0)
    with pytest.raises(paged.PagedAttentionError, match="TS1510"):
        paged.paged_attention_kernel(q, kp, vp, table, pos, 0, 7, 1.0)    # pool not whole blocks


@pytest.mark.parametrize("v", [7, 320, 1000, 8192])
def test_logprobs_of_a_batch_equal_each_row_alone(v):
    g = np.random.Generator(np.random.PCG64(v))
    x = (g.standard_normal((33, v)) * 4).astype(np.float32)
    rows = logprobs_rows(x)
    for i in range(33):
        assert np.array_equal(logprobs_f64(x[i]), rows[i])
        assert np.array_equal(logprobs_rows(x[i:i + 1])[0], rows[i])
    ref = torch.log_softmax(torch.from_numpy(x).double(), -1).numpy()
    assert np.abs(rows - ref).max() < 1e-12


@pytest.mark.parametrize("device", DEVICES)
def test_compiled_step_uses_the_fused_kernel_and_updates_pools_in_place(device):
    """On CUDA the index_copy steps write into the pools; the CPU executor copies the result into them
    at the end (same tensors either way)."""
    m = TinyLM(config("tiny"))
    r = StepRunner(m, device)
    lib = r.compiled.report.to_text()
    assert f"truestar paged_attention ({'triton' if device == 'cuda' else 'numba'})" in lib
    assert "index_select" not in lib
    eng = Engine(m, runner=r, max_batch=4)
    kp = eng.kp
    s = eng.submit(Request(list(range(1, 12)), max_tokens=5))
    eng.run_until_idle()
    assert eng.kp is kp and len(s.out) == 5
    assert r.compiled.last_update_inplace or device == "cpu"


def test_a_table_entry_out_of_range_is_caught():
    m = TinyLM(config("tiny"))
    r = StepRunner(m, "cpu")
    eng = Engine(m, runner=r)
    eng.warmup()
    n = 2
    table = torch.full((n, m.c.width), 10 ** 6, dtype=torch.int64)
    with pytest.raises(Exception, match="paged_attention"):
        r(torch.zeros(n, 1, dtype=torch.int64), torch.ones(n, 1, dtype=torch.int64),
          torch.arange(n).reshape(n, 1), table, eng.kp, eng.vp)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_graph_per_row_count_bitwise_with_the_ordinary_call():
    m = TinyLM(config("tiny"))
    g = StepRunner(m, "cuda")
    plain = StepRunner(m, "cuda", inplace=False)
    reqs = [Request([int(t) for t in np.arange(3 + 5 * i) % 250], max_tokens=7 + i, rid=f"r{i}") for i in range(5)]
    outs = []
    for r in (g, plain):
        eng = Engine(m, runner=r, max_batch=8)
        seqs = [eng.submit(Request(q.prompt, max_tokens=q.max_tokens)) for q in reqs]
        eng.run_until_idle()
        outs.append([(s.out, s.logprobs) for s in seqs])
    assert outs[0] == outs[1]
    assert g.call.replays > 0 and len(g.call._entries) >= 2


def _bad_cases(block=8, m=5, nb=12):
    """(description, table, pos) with one out of range value each, on the case of _case()."""
    q, kp, vp, table, pos = _case(block=block, m=m, nb=nb)
    out = []
    p = pos.clone()
    p[2, 0] = m * block                        # one past the last slot the table can address
    out.append(("pos past the table", table, p))
    p = pos.clone()
    p[3, 0] = -1
    out.append(("negative pos", table, p))
    t = table.clone()
    t[1, 0] = nb                               # row 1 reads every block (pos = m * block - 1)
    out.append(("table entry past the pool", t, pos))
    t = table.clone()
    t[1, m - 1] = -1                           # a negative entry would wrap to the last block
    out.append(("negative table entry", t, pos))
    return q, kp, vp, out


@pytest.mark.parametrize("fn", ["reference", "kernel"])
def test_out_of_range_positions_and_table_entries_are_refused_on_cpu(fn):
    q, kp, vp, bad = _bad_cases()
    for what, table, pos in bad:
        with pytest.raises(paged.PagedAttentionError, match="TS1510"):
            if fn == "reference":
                paged.reference(q.double(), kp.double(), vp.double(), table, pos, 1, 8, 0.3)
            else:
                paged.paged_attention_kernel(q, kp, vp, table, pos, 1, 8, 0.3)
    q, kp, vp, table, pos = _case()
    with pytest.raises(paged.PagedAttentionError, match="TS1510"):
        paged.paged_attention_kernel(q, kp, vp, table, pos, 3, 8, 0.3)      # layer 3 of a 3 layer pool
    # an entry the row never reads (a block past its position) may hold anything
    t = table.clone()
    pos2 = pos.clone()
    pos2[0, 0] = 0
    t[0, 1:] = -7
    ref = paged.reference(q.double(), kp.double(), vp.double(), t, pos2, 1, 8, 0.3)
    got = paged.paged_attention_kernel(q, kp, vp, t, pos2, 1, 8, 0.3)
    assert torch.isfinite(ref).all() and torch.isfinite(got).all()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_out_of_range_rows_are_nan_on_cuda_and_other_rows_keep_their_bits():
    """On CUDA the check runs in the kernel (no host read, so a CUDA graph can hold it): a row whose
    position or used table entries are out of range reads nothing and comes out NaN."""
    q, kp, vp, bad = _bad_cases()
    q, kp, vp = q.cuda(), kp.cuda(), vp.cuda()
    _, _, _, table0, pos0 = _case()
    good = paged.paged_attention_kernel(q, kp, vp, table0.cuda(), pos0.cuda(), 1, 8, 0.3)
    for (what, table, pos), row in zip(bad, (2, 3, 1, 1)):
        got = paged.paged_attention_kernel(q, kp, vp, table.cuda(), pos.cuda(), 1, 8, 0.3)
        assert torch.isnan(got[row]).all(), what
        others = [i for i in range(q.shape[0]) if i != row]
        assert torch.equal(got[others], good[others]), what
