"""Owner computes gather for CPU row scatters (compiler/scatter_owner.py, docs/SCATTER.md).

A dim 0 ``scatter_add`` whose index repeats one id per row (an embedding gradient) runs as one stable
counting sort of the ids and one prange iteration per output row adding its rows in increasing
position. These tests hold it to the column walker it replaces (``gather_native.SCATTER_OWNER = False``) and to
torch's CPU ``scatter_add_``, bit for bit: random ids, many duplicates, a single id, mostly empty
segments, negative ids, NaN payloads, infinities and -0, strided operands, every integer index type
and one or two threads. Out of range ids are refused as before, and every scatter of one call that
reads the same ids sorts them once.
"""

import pytest
import torch

numba = pytest.importorskip("numba")

from truestar import ir  # noqa: E402
from truestar.compiler import compile_program, gather_native as GN, scatter_owner as SO  # noqa: E402
from truestar.ir.autodiff import grad  # noqa: E402

F32, F64 = torch.float32, torch.float64


def _g(seed):
    return torch.Generator().manual_seed(seed)


def _wide(shape, dtype, seed):
    """Values over a wide exponent range, so a different order of the additions shows in the bits."""
    g = _g(seed)
    return (torch.randn(*shape, generator=g, dtype=F64) * torch.exp(6 * torch.randn(*shape, generator=g, dtype=F64))
            ).to(dtype)


def _bits(t):
    return t.view(torch.int32) if t.dtype == F32 else t.view(torch.int64)


def _walker(x, i, src, monkeypatch):
    monkeypatch.setattr(GN, "SCATTER_OWNER", False)
    got = GN.scatter_add({"dim": 0}, [x, i, src], "numba")
    monkeypatch.setattr(GN, "SCATTER_OWNER", True)
    return got


def _same_three_ways(x, ids, src, monkeypatch, cols=None, two_nans=None):
    """Owner rows, column walker and torch give the same bits; returns the owner result.

    two_nans: a bool mask of the outputs where two NaN operands meet. Which payload torch keeps there
    depends on its build (its Windows build adds the two operands the other way round), so at those
    positions the caller checks Truestar's value itself and torch is compared everywhere else."""
    C = x.shape[1] if cols is None else cols
    i = ids[:, None].expand(ids.shape[0], C)
    info = {}
    out, flag, _ = GN.scatter_add({"dim": 0}, [x, i, src], "numba", info=info)
    assert info["form"] == "owner rows"
    assert int(flag[0]) == 0
    w = _walker(x, i, src, monkeypatch)
    want = x.clone().scatter_add_(0, i.to(torch.int64) % x.shape[0], src)
    if two_nans is not None:
        want = torch.where(two_nans, out, want)
    assert torch.equal(_bits(out), _bits(want))
    if w is not None:       # the walker declines an index over 64 times its columns (the torch step)
        assert torch.equal(_bits(out), _bits(w[0]))
    return out


CASES = {
    "random": lambda N, M, g: torch.randint(0, N, (M,), generator=g),
    "many_duplicates": lambda N, M, g: torch.randint(0, min(3, N), (M,), generator=g),
    "all_one_index": lambda N, M, g: torch.full((M,), N // 2, dtype=torch.int64),
    "empty_segments": lambda N, M, g: torch.randint(0, 4, (M,), generator=g) * (N // 4),
    "negative": lambda N, M, g: torch.randint(-N, N, (M,), generator=g),
}


@pytest.mark.parametrize("dtype", [F32, F64])
@pytest.mark.parametrize("case", sorted(CASES))
def test_owner_rows_equal_the_column_walker_and_torch_bitwise(dtype, case, monkeypatch):
    for k, (N, C, M) in enumerate([(37, 9, 300), (8, 33, 1000), (1, 5, 64), (200, 16, 7)]):
        ids = CASES[case](N, M, _g(k))
        _same_three_ways(_wide((N, C), dtype, k), ids, _wide((M, C), dtype, k + 50), monkeypatch)


def test_long_index_over_few_columns_keeps_the_torch_step_and_owner_rows_equal_it(monkeypatch):
    """Token counts over a vocabulary (an index over 64 times its columns): the compiled step keeps
    the torch step there (faster at 8 threads, docs/SCATTER.md); the owner form called directly
    gives torch's bits."""
    ids = torch.randint(0, 50, (4000,), generator=_g(3))
    x, src = _wide((50, 4), F32, 1), _wide((4000, 4), F32, 2)
    i = ids[:, None].expand(4000, 4)
    assert GN.scatter_add({"dim": 0}, [x, i, src], "numba") is None
    assert _walker(x, i, src, monkeypatch) is None
    out, bad = SO.scatter_rows(x, i, src)
    assert not bad and torch.equal(_bits(out), _bits(x.clone().scatter_add_(0, i, src)))


@pytest.mark.parametrize("itype", [torch.int64, torch.int32, torch.int16, torch.int8])
def test_every_integer_index_type(itype, monkeypatch):
    ids = torch.randint(-20, 20, (500,), generator=_g(4)).to(itype)
    _same_three_ways(_wide((20, 8), F32, 5), ids, _wide((500, 8), F32, 6), monkeypatch)


def test_strided_operands_and_a_partial_index(monkeypatch):
    """x transposed (column stride above 1), src a slice of a wider tensor, and an index narrower
    than x (the columns past it are copied), each equal to the walker and torch."""
    ids = torch.randint(0, 11, (90,), generator=_g(7))
    x = _wide((13, 11), F64, 8).t()                        # [11, 13], strides (1, 11)
    src = _wide((95, 20), F64, 9)[:, 3:16]                 # [95, 13], row stride 20
    _same_three_ways(x, ids, src, monkeypatch)
    _same_three_ways(x, ids, src, monkeypatch, cols=5)     # index [90, 5]: columns 5.. keep x
    one = ids[:50, None]                                   # one column, no expand
    out, _, _ = GN.scatter_add({"dim": 0}, [x, one, src], "numba")
    assert torch.equal(out, x.clone().scatter_add_(0, one, src))


def test_nan_payloads_infinities_and_negative_zero_keep_their_bits(monkeypatch):
    """Two NaN payloads, +inf and -inf (their sum is NaN), -0 + -0 (stays -0), a -0 row that no id
    names (stays -0) and +0 + -0: the owner form adds them in the walker's order with its operands,
    so every bit pattern, the NaN payload included, is the walker's, and torch's wherever torch's
    own build fixes it. Where two NaNs meet (row 1, column 1) the sum is the first operand quieted:
    the running sum, nan_b with its quiet bit set (0x7FE00002), on x86 and arm64 alike."""
    def f(v):
        return torch.tensor(v, dtype=torch.int32).view(F32)
    nan_a, nan_b = f(0x7FC00001), f(0x7FA00002)            # a quiet and a signalling payload
    x = torch.zeros(6, 4)
    x[0] = -0.0
    x[5] = -0.0                                            # no id names row 5
    x[3, 0] = nan_a
    ids = torch.tensor([0, 1, 1, 2, 3, 0, 1, 4, 2])
    src = torch.zeros(9, 4)
    src[:, :] = -0.0
    src[1, 0], src[2, 0] = float("inf"), float("-inf")     # row 1, column 0: inf + -inf
    src[1, 1], src[6, 1] = nan_b, nan_a                    # row 1, column 1: two payloads in order
    src[3, 2], src[8, 2] = float("inf"), 1.0               # row 2: inf + 1
    src[4, 1] = nan_b                                      # row 3: x's NaN in column 0, another in 1
    src[7, 3] = 0.0                                        # row 4, column 3: +0 (x) + +0; columns 0 to 2: +0 + -0
    two_nans = torch.zeros(6, 4, dtype=torch.bool)
    two_nans[1, 1] = True
    out = _same_three_ways(x, ids, src, monkeypatch, two_nans=two_nans)
    assert out[1, 1:2].view(torch.int32).item() == 0x7FE00002
    neg0 = torch.full((4,), -0x80000000, dtype=torch.int32)
    assert torch.equal(out[5].view(torch.int32), neg0) and torch.equal(out[0].view(torch.int32), neg0)
    assert torch.isnan(out[1, 0]) and torch.isnan(out[1, 1]) and out[2, 2] == float("inf")


def test_out_of_range_ids_are_refused_as_before(monkeypatch):
    x, src = _wide((5, 3), F32, 1), _wide((4, 3), F32, 2)
    for bad in ([0, 5, 1, 2], [-6, 0, 0, 0]):
        i = torch.tensor(bad)[:, None].expand(4, 3)
        assert int(GN.scatter_add({"dim": 0}, [x, i, src], "numba")[1][0]) == 1
        assert int(_walker(x, i, src, monkeypatch)[1][0]) == 1
        assert SO.scatter_rows(x, i, src)[1] is True


def test_thread_count_does_not_change_bits():
    ids = torch.randint(0, 64, (3000,), generator=_g(11))
    x, src = _wide((64, 40), F32, 12), _wide((3000, 40), F32, 13)
    i = ids[:, None].expand(3000, 40)
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = SO.scatter_rows(x, i, src)[0]
        numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
        two = SO.scatter_rows(x, i, src)[0]
    finally:
        numba.set_num_threads(before)
    assert torch.equal(_bits(one), _bits(two))


def test_the_counting_sort_is_stable_and_cached_by_entries():
    ids = torch.tensor([3, -1, 0, 3, 3, 1, 0])
    o = SO.row_order(ids, 4)
    assert o.off.tolist() == [0, 2, 3, 3, 7] and o.perm.tolist() == [2, 6, 5, 0, 1, 3, 4] and not o.bad
    c = SO.SortCache()
    a = c.get(ids, 4)
    assert c.get(ids.clone(), 4) is a                      # another tensor, the same entries
    assert c.get(ids.to(torch.int32), 4) is not a          # another dtype
    assert c.get(torch.tensor([3, -1, 0, 3, 3, 1, 1]), 4) is not a
    assert c.get(ids, 5) is not a
    assert (c.hits, c.sorts) == (1, 4)


def test_refusals_name_their_codes():
    x, src = torch.zeros(4, 3), torch.zeros(5, 3)
    i = torch.zeros(5, 3, dtype=torch.int64)               # materialized, not one id per row
    i[0, 1] = 1
    with pytest.raises(SO.ScatterOwnerError, match="TS2150"):
        SO.scatter_rows(x, i, src)
    with pytest.raises(SO.ScatterOwnerError, match="TS2150"):
        SO.scatter_rows(x.double(), i[:, :1], src)
    with pytest.raises(SO.ScatterOrderError, match="TS2151"):
        SO.scatter_rows(x, i[:, :1], src, order="fast")
    assert SO.ScatterOwnerError.code == "TS2150" and SO.ScatterOrderError.code == "TS2151"


# ----------------------------------------------------------------------------- compiled programs


def _two_embeddings(V=300, H=24):
    """Two tables indexed by the same ids (a token embedding and a second table sharing them): the
    gradient program has two row scatters reading one id vector."""
    b = ir.Builder("emb2")
    ids = b.input("ids", torch.int64, ("M",))
    w1 = b.param("w1", torch.randn(V, H, generator=_g(1), dtype=F64))
    w2 = b.param("w2", torch.randn(V, H, generator=_g(2), dtype=F64))
    y = b.op("add", b.op("index_select", w1, ids, dim=0), b.op("index_select", w2, ids, dim=0))
    return grad(b.build([y]), ["w1", "w2"], seed="input")


def test_compiled_embedding_gradients_sort_the_shared_ids_once(monkeypatch):
    prog = _two_embeddings()
    calls = []
    real = SO.row_order

    def counted(ids, rows):
        calls.append(rows)
        return real(ids, rows)
    monkeypatch.setattr(SO, "row_order", counted)
    cp = compile_program(prog, "cpu", "float32")
    ids = torch.randint(0, 300, (700,), generator=_g(5))
    d = torch.randn(700, 24, generator=_g(6))
    outs = cp([ids, d])
    calls.clear()
    outs = cp([ids, d])
    assert calls == [300]                                  # two scatters, one sort per call
    for _ in range(2):                                     # later calls (a CPU tape may replay them)
        again = cp([ids, d])
        assert all(torch.equal(_bits(a), _bits(b)) for a, b in zip(outs, again))
    other = torch.randint(0, 300, (700,), generator=_g(9))  # new ids in the same buffers: sorted again
    assert not torch.equal(cp([other, d])[1], outs[1])
    monkeypatch.setattr(GN, "SCATTER_OWNER", False)
    old = compile_program(prog, "cpu", "float32")([ids, d])
    for a, b in zip(outs, old):
        assert torch.equal(_bits(a), _bits(b))
    want = ir.run(prog, ids, d.double())
    for a, w in zip(outs[1:], want[1:]):
        assert (a.double() - w).abs().max().item() < 1e-5 * (w.abs().max().item() + 1)


def test_compiled_program_reports_the_form_and_refuses_a_bad_id():
    cp = compile_program(_two_embeddings(), "cpu", "float32")
    cp([torch.tensor([0, 299, 5]), torch.randn(3, 24)])
    step = next(s for s in cp.plan.steps if s.ops() == ["scatter_add"])
    assert "owner rows" in step.entry()["impl"]
    with pytest.raises(ir.IRError, match="out of range"):
        cp([torch.tensor([0, 300, 5]), torch.randn(3, 24)])
