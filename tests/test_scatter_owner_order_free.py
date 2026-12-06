"""The order free variant of the CPU row scatter (``order="order_free"``, ``TRUESTAR_SCATTER_ORDER``;
compiler/scatter_owner.py, docs/SCATTER.md).

Each output row's terms (its entry of x and the source rows of its ids) are summed by the order
free sum of kernel/ordersum.py. Checked here: equal bit for bit to the NumPy definition
(``order_free_sum_numpy``) row by row, special values included; the same bits for every order of
the ids, where the position order sum changes; its own golden digests next to the position order
ones (the two differ); opt in only, in a compiled program too; refusals named.
"""

import hashlib

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar import ir  # noqa: E402
from truestar.compiler import compile_program, scatter_owner as SO  # noqa: E402
from truestar.ir.autodiff import grad  # noqa: E402
from truestar.kernel.ordersum import OrderFreeSumError, order_free_sum_numpy  # noqa: E402

F32 = torch.float32


def _g(seed):
    return torch.Generator().manual_seed(seed)


def _wide(shape, seed):
    g = _g(seed)
    return (torch.randn(*shape, generator=g, dtype=torch.float64)
            * torch.exp(8 * torch.randn(*shape, generator=g, dtype=torch.float64))).to(F32)


def _numpy_rows(x, ids, src, C=None):
    """The definition: row r is order_free_sum_numpy over [x[r], src[m] for m with id r], over the
    first C columns (the rest keep x)."""
    N = x.shape[0]
    C = x.shape[1] if C is None else C
    k = ids.to(torch.int64) % N
    want = x.clone().numpy()
    for r in range(N):
        terms = np.concatenate([x[r:r + 1, :C].numpy(), src[k == r][:, :C].numpy()], 0)
        want[r, :C] = order_free_sum_numpy(terms, axis=0)
    return want


def _run(x, ids, src, order="order_free"):
    out, bad = SO.scatter_rows(x, ids[:, None].expand(ids.shape[0], x.shape[1]), src, order=order)
    assert not bad
    return out


@pytest.mark.parametrize("N,C,M", [(31, 7, 400), (1, 4, 300), (50, 9, 20), (6, 130, 2000)])
def test_order_free_rows_equal_the_numpy_definition(N, C, M):
    ids = torch.randint(-N, N, (M,), generator=_g(N))
    x, src = _wide((N, C), 1), _wide((M, C), 2)
    got = _run(x, ids, src)
    assert np.array_equal(got.numpy().view(np.int32), _numpy_rows(x, ids, src).view(np.int32))


def test_special_values_follow_the_order_free_rules():
    """NaN anywhere gives the canonical NaN, +inf with -inf gives NaN, one sign of inf gives it, a
    zero total is +0 even from -0 terms, subnormal terms are kept; a column past the index keeps
    x's bits."""
    def f(v):
        return torch.tensor(v, dtype=torch.int32).view(F32)
    x = torch.full((5, 4), -0.0)
    x[4, 3] = f(0x7FA00002)                                # past the index's 3 columns: copied
    ids = torch.tensor([0, 0, 1, 1, 2, 3, 3])
    src = torch.full((7, 4), -0.0)
    src[0, 0], src[1, 0] = f(0x7FC00001), 1.0              # NaN payload
    src[2, 0], src[3, 0] = float("inf"), float("-inf")
    src[4, 0] = float("-inf")
    src[5, 0], src[6, 0] = f(1), f(3)                      # subnormals: 4 * 2**-149 exactly
    out = SO.scatter_rows(x, ids[:, None].expand(7, 3), src, order="order_free")[0]
    b = out.view(torch.int32)
    assert b[0, 0] == 0x7FC00000 and b[1, 0] == 0x7FC00000
    assert out[2, 0] == float("-inf") and b[3, 0] == 4
    assert b[0, 1] == 0 and b[4, 0] == 0                   # -0 terms only: +0 (row 4: x alone)
    assert b[4, 3] == 0x7FA00002
    assert np.array_equal(b.numpy(), _numpy_rows(x, ids, src, C=3).view(np.int32))


def test_any_order_of_the_ids_gives_the_same_bits_where_position_order_does_not():
    N, C, M = 8, 16, 3000
    ids = torch.randint(0, N, (M,), generator=_g(3))
    x, src = _wide((N, C), 4), _wide((M, C), 5)
    free, pos = _run(x, ids, src), _run(x, ids, src, "position")
    moved_pos = []
    for seed in range(4):
        p = torch.randperm(M, generator=_g(10 + seed))
        assert torch.equal(_run(x, ids[p], src[p]).view(torch.int32), free.view(torch.int32))
        moved_pos.append(not torch.equal(_run(x, ids[p], src[p], "position").view(torch.int32),
                                         pos.view(torch.int32)))
    assert all(moved_pos)       # the control: these terms do show a reordering in position order


def _golden_case():
    """Inputs from integer arithmetic only (no generator), so the digests do not follow a library."""
    N, C, M = 64, 12, 1500
    m = torch.arange(M, dtype=torch.int64)
    ids = (m * m * 13 + 5 * m + 7) % N
    mc = m[:, None] * 31 + torch.arange(C)[None, :] * 17
    src = (((mc % 97) - 48).double() * torch.pow(2.0, ((mc % 41) - 20).double()) / 3).to(F32)
    r = torch.arange(N * C, dtype=torch.int64).reshape(N, C)
    x = (((r % 13) - 6).double() * torch.pow(2.0, ((r % 23) - 11).double()) / 7).to(F32)
    return x, ids, src


GOLDEN = {
    "position": "80e303a841ddc980626d550463971faf1a0ae0386924fbf4c487510e910ffece",
    "order_free": "a1b34106ff1d33033c5e26527960c0150bdaebdeae2b31194b9f4e1e26db9627",
}


@pytest.mark.parametrize("order", sorted(GOLDEN))
def test_golden_digests(order):
    x, ids, src = _golden_case()
    out = _run(x, ids, src, order)
    assert hashlib.sha256(out.contiguous().view(torch.int32).numpy().tobytes()).hexdigest() == GOLDEN[order]
    if order == "position":         # the position golden is torch's CPU scatter_add_ of the same case
        t = x.clone().scatter_add_(0, ids[:, None].expand(ids.shape[0], x.shape[1]), src)
        assert torch.equal(t.view(torch.int32), out.view(torch.int32))


def test_the_two_variants_differ_and_order_free_is_closer_to_exact():
    x, ids, src = _golden_case()
    free, pos = _run(x, ids, src), _run(x, ids, src, "position")
    exact = x.double().clone().index_add_(0, ids, src.double())
    assert not torch.equal(free.view(torch.int32), pos.view(torch.int32))
    assert (free.double() - exact).abs().sum() < (pos.double() - exact).abs().sum()


# ----------------------------------------------------------------------------- opt in, compiled


def _emb_grad(V=200, H=16, dtype=torch.float64):
    b = ir.Builder("emb")
    ids = b.input("ids", torch.int64, ("M",))
    w = b.param("w", torch.randn(V, H, generator=_g(1), dtype=dtype))
    return grad(b.build([b.op("index_select", w, ids, dim=0)]), ["w"], seed="input")


def _scatter_impl(cp):
    return next(s for s in cp.plan.steps if s.ops() == ["scatter_add"]).entry()["impl"]


def test_compiled_order_free_is_opt_in_and_checked(monkeypatch):
    prog = _emb_grad()
    ids = torch.randint(0, 200, (900,), generator=_g(7))
    d = _wide((900, 16), 8)
    default = compile_program(prog, "cpu", "float32")
    pos = default([ids, d])[1]
    assert "owner rows" in _scatter_impl(default) and "order free" not in _scatter_impl(default)
    monkeypatch.setenv("TRUESTAR_SCATTER_ORDER", "order_free")
    cp = compile_program(prog, "cpu", "float32")
    free = cp([ids, d])[1]                                 # first call: checked against float64
    assert "owner rows, order free sum" in _scatter_impl(cp)
    want = _numpy_rows(torch.zeros(200, 16), ids, d)
    assert np.array_equal(free.numpy().view(np.int32), want.view(np.int32))
    assert not torch.equal(free.view(torch.int32), pos.view(torch.int32))


def test_refusals():
    x, src = torch.zeros(4, 3, dtype=torch.float64), torch.zeros(5, 3, dtype=torch.float64)
    i = torch.zeros(5, 1, dtype=torch.int64)
    with pytest.raises(OrderFreeSumError, match="TS1080"):
        SO.scatter_rows(x, i, src, order="order_free")


def test_an_unknown_order_in_the_switch_is_refused_at_compile(monkeypatch):
    monkeypatch.setenv("TRUESTAR_SCATTER_ORDER", "fastest")
    with pytest.raises(SO.ScatterOrderError, match="TS2151"):
        compile_program(_emb_grad(), "cpu", "float32")
