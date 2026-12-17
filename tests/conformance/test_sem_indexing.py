"""Conformance corpus for docs/SEMANTICS.md, section "Indexing, ordering, shape and creation ops".

Cases are generated: rows aimed at the tie rules (equal values, signed zeros, NaN with payloads,
infinities), the index windows ([-n, n) and [0, n)), the rounding of created values (round to nearest
even at the 2**24 boundary, subnormal underflow), and every refusal. Compiled CPU programs are few
and batched (one per family of rules); reference rules run on the float64 reference interpreter.
"""

from __future__ import annotations

import math

import pytest
import torch

import semharness as sh
import truestar
from truestar import Tensor, ops
from truestar.compiler.checks import SentinelError
from truestar.frontend.errors import FrontendError, FrontendShapeError, UnsupportedConstructError
from truestar.ir.core import IRError

NAN = float("nan")
INF = float("inf")

# quiet NaNs with payloads, both signs, so a copy that rebuilds NaN is visible
NAN_A, NAN_B = 0x7FC00123, 0xFFC00456


def _f32(bits_list):
    return sh.tensor_from_bits(bits_list, torch.float32)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    if a.dtype.is_floating_point:
        return sh.as_bits(a) == sh.as_bits(b)
    return torch.equal(a, b)


def _special_grid() -> torch.Tensor:
    """A [4, 6] float32 tensor holding signed zeros, infinities, NaN payloads, subnormals, normals."""
    us = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, NAN_A, NAN_B,
          0x00000001, 0x807FFFFF, 0x00800000, 0x7F7FFFFF, 0x3F800000, 0xBF800000]
    base = _f32(us)
    rest = sh.seeded(12, seed=3)
    return torch.cat([base, rest]).reshape(4, 6).contiguous()


# ----------------------------------------------------------------------------- oracles


def _key(v: float):
    return (1, 0.0) if math.isnan(v) else (0, v)


def _stable_sort(row, descending: bool):
    """Indices of a stable sort with NaN as the largest value (the rule, written in Python)."""
    idx = list(range(len(row)))
    if descending:
        return sorted(idx, key=lambda i: (0, 0.0) if math.isnan(row[i]) else (1, -row[i]))
    return sorted(idx, key=lambda i: _key(row[i]))


def _first_extreme(row, largest: bool) -> int:
    nans = [i for i, v in enumerate(row) if math.isnan(v)]
    if nans:
        return nans[0]
    ext = max(row) if largest else min(row)
    return next(i for i, v in enumerate(row) if v == ext)


# rows aimed at the order rules: ties, signed zeros, NaN (with payloads), infinities
ORDER_ROWS = [
    [3.0, 1.0, 3.0, 0.0, 1.0, 3.0],                 # ties of the max, ties of the min
    [NAN, 2.0, NAN, 5.0, -INF, 5.0],                # NaN first and later; two maxima
    [-0.0, 0.0, -0.0, 0.0, -0.0, 0.0],              # signed zeros only
    [0.0, -0.0, 0.0, -0.0, 1.0, -1.0],              # +0 before -0
    [INF, 1.0, INF, -INF, -INF, 0.5],               # infinities tie
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],                 # all equal
    [2.0 ** -149, -2.0 ** -149, 0.0, -0.0, 2.0 ** -126, -2.0 ** -126],   # subnormals around zero
    [5.0, 4.0, 3.0, 2.0, 1.0, NAN],                 # NaN last only
]


def _order_input() -> torch.Tensor:
    x = torch.tensor(ORDER_ROWS, dtype=torch.float32)
    # NaN payloads: row 1 holds two different NaNs, so sorting keeps each one at its own place
    flat = x.view(torch.int32).clone()
    flat[1, 0] = torch.tensor(NAN_A, dtype=torch.int64).to(torch.int32)
    flat[1, 2] = torch.tensor(NAN_B, dtype=torch.int64).to(torch.int32)
    return flat.view(torch.float32)


def order_ops(x):
    va, ia = ops.sort(x, dim=-1)
    vd, idd = ops.sort(x, dim=-1, descending=True)
    tl, til = ops.topk(x, 3, dim=-1)
    ts, tis = ops.topk(x, 3, dim=-1, largest=False)
    return (va, ia, vd, idd, tl, til, ts, tis, ops.argmax(x, dim=-1), ops.argmin(x, dim=-1),
            ops.argmax(x), ops.argmin(x, dim=1, keepdim=True))


_CACHE = {}


def _order_cpu():
    if "order" not in _CACHE:
        x = _order_input()
        f = sh.native(order_ops, x, executor="cpu")
        _CACHE["order"] = (x, f(x), f(x))
    return _CACHE["order"]


# ----------------------------------------------------------------------------- argmax, argmin


@pytest.mark.semantics("SEM-ARGMAX-1")
def test_argmax_shapes_and_dtype():
    x = sh.seeded(2, 3, 4, seed=1)
    def f(x):
        return (ops.argmax(x), ops.argmax(x, keepdim=True), ops.argmax(x, dim=1), ops.argmin(x, dim=-1, keepdim=True),
                ops.argmax(x, dim=0))
    outs = sh.run(f, x)
    assert [tuple(o.shape) for o in outs] == [(), (1, 1, 1), (2, 4), (2, 3, 1), (3, 4)]
    assert all(o.dtype == torch.int64 for o in outs)
    assert int(outs[0]) == int(torch.argmax(x)) and torch.equal(outs[2], torch.argmax(x, 1))
    xi = torch.tensor([[3, 1, 3], [0, 5, 5]])
    def g(x):
        return ops.argmax(x, dim=1), ops.argmin(x, dim=1)
    a, b = sh.run(g, xi)
    assert a.tolist() == [0, 1] and b.tolist() == [1, 0]
    def h(x):
        return ops.argmax(x), ops.argmin(x, 0)
    a, b = sh.run(h, torch.tensor(2.5))
    assert a.shape == () and int(a) == 0 and int(b) == 0


@pytest.mark.semantics("SEM-ARGMAX-2", "SEM-ARGMAX-3")
def test_argmax_ties_signed_zero_nan_reference():
    x = _order_input()
    outs = sh.run(order_ops, x)
    amax, amin = outs[8], outs[9]
    rows = x.double().tolist()
    assert amax.tolist() == [_first_extreme(r, True) for r in rows]
    assert amin.tolist() == [_first_extreme(r, False) for r in rows]
    assert amax.tolist()[:4] == [0, 0, 0, 4] and amin.tolist()[:4] == [3, 0, 0, 5]
    flat = [v for r in rows for v in r]
    assert int(outs[10]) == _first_extreme(flat, True) == 6      # the first NaN of the flattened tensor


@pytest.mark.semantics("SEM-ARGMAX-2", "SEM-ARGMAX-3", "SEM-ARGMAX-5", "SEM-SORT-4", "SEM-TOPK-4")
def test_order_ops_compiled_cpu_equal_reference():
    x, got, again = _order_cpu()
    ref = sh.run(order_ops, x)
    for g, r, a in zip(got, ref, again):
        if g.dtype.is_floating_point:
            assert _bits_equal(g, r.to(torch.float32))
        else:
            assert torch.equal(g, r)
        assert _bits_equal(g, a)                  # run to run
    sh.golden("order/sort_topk_arg", *got)


@pytest.mark.semantics("SEM-ARGMAX-4")
def test_argmax_refusals():
    def f(x):
        return ops.argmax(x, dim=1)
    with pytest.raises(FrontendShapeError, match="bool"):
        sh.run(f, torch.ones(2, 3, dtype=torch.bool))
    with pytest.raises(FrontendShapeError, match="empty dim"):
        sh.run(f, torch.ones(2, 0))
    def g(x, d):
        return ops.argmin(x, dim=d)
    with pytest.raises(FrontendShapeError, match="out of range"):
        sh.run(g, torch.ones(2, 3), 2)
    def h(x):
        return ops.argmax(x)
    with pytest.raises(IRError, match="empty"):
        sh.run(h, torch.ones(0, 3))
    # an empty dim that is not reduced is fine: an empty result
    def k(x):
        return ops.argmax(x, dim=0)
    assert sh.run(k, torch.ones(2, 0)).shape == (0,)


@pytest.mark.semantics("SEM-ARGMAX-6")
def test_argmax_16_bit_ties_judged_by_the_proven_band():
    """Three logits 2.1806640625, 2.1884765625, 2.1943359375 (float64 picks the last) are all 2.1875
    in bfloat16: the compiled bfloat16 program returns the first, accepted as a near tie within the
    band; float32 returns float64's index with no near tie."""
    import warnings

    from truestar.compiler import compile_program
    from truestar.compiler import runtime as R
    from truestar.ir.core import Builder
    b = Builder("sem_argmax6")
    x = b.input("x", torch.float32, ("B", 8))
    logits = b.op("matmul", x, b.param("w", torch.cat([torch.eye(4), torch.eye(4)], 0)))
    prog = b.build([b.op("argmax", logits, dim=1)])
    xv = torch.zeros(2, 8)
    xv[0, :4] = 2.0
    xv[0, 4:] = torch.tensor([0.1806640625, 0.1884765625, 0.1943359375, -1.0])
    xv[1, :4] = torch.tensor([0.5, -1.0, 0.25, 3.0])
    cp = compile_program(prog, "cpu", "bfloat16")
    with pytest.warns(R.NearTieWarning, match="SEM-ARGMAX-6"):
        out = cp([xv])
    out = out[0] if isinstance(out, (list, tuple)) else out
    assert out.tolist() == [0, 3]
    [tie] = cp.near_ties
    assert tie["short"] <= tie["band"] and tie["at"] == [0]
    cp32 = compile_program(prog, "cpu", "float32")
    with warnings.catch_warnings():
        warnings.simplefilter("error", R.NearTieWarning)
        o32 = cp32([xv])
    o32 = o32[0] if isinstance(o32, (list, tuple)) else o32
    assert o32.tolist() == [2, 3]


# ----------------------------------------------------------------------------- sort


@pytest.mark.semantics("SEM-SORT-1")
def test_sort_shapes_dtypes():
    def f(x):
        return ops.sort(x, dim=0, descending=True)
    xi = torch.tensor([[3, 1, 3], [0, 5, 5]])
    v, i = sh.run(f, xi)
    assert v.dtype == torch.int64 and i.dtype == torch.int64 and v.shape == i.shape == (2, 3)
    assert v.tolist() == [[3, 5, 5], [0, 1, 3]] and i.tolist() == [[0, 1, 1], [1, 0, 0]]
    v, i = sh.run(f, torch.tensor(1.5))
    assert v.shape == () and float(v) == 1.5 and int(i) == 0
    def g(x):
        return ops.sort(x, dim=1)
    v, i = sh.run(g, torch.ones(2, 0))
    assert v.shape == (2, 0) and i.shape == (2, 0)


@pytest.mark.semantics("SEM-SORT-2", "SEM-SORT-3")
def test_sort_stable_nan_last_signed_zero_reference():
    x = _order_input()
    va, ia, vd, idd = sh.run(order_ops, x)[:4]
    rows = x.double().tolist()
    assert ia.tolist() == [_stable_sort(r, False) for r in rows]
    assert idd.tolist() == [_stable_sort(r, True) for r in rows]
    # descending is not the reverse of ascending: ties keep input order both ways
    assert ia[0].tolist() == [3, 1, 4, 0, 2, 5] and idd[0].tolist() == [0, 2, 5, 1, 4, 3]
    # signed zeros are equal: input order, so -0 and +0 interleave as given
    assert ia[2].tolist() == list(range(6)) and idd[3].tolist() == [4, 0, 1, 2, 3, 5]
    # values are the input entries at those indices, bit for bit (NaN payloads go with their place)
    for r in range(x.shape[0]):
        assert _bits_equal(va[r].float(), x[r][ia[r]]) and _bits_equal(vd[r].float(), x[r][idd[r]])
    assert ia[1].tolist()[-2:] == [0, 2] and idd[1].tolist()[:2] == [0, 2]


@pytest.mark.semantics("SEM-SORT-2", "SEM-SORT-3", "SEM-SORT-4")
def test_sort_compiled_nan_payloads_follow_positions():
    x, got, _ = _order_cpu()
    va, ia, vd, idd = got[:4]
    assert sh.as_bits(va[1])[-2:] == [NAN_A, NAN_B]
    assert sh.as_bits(vd[1])[:2] == [NAN_A, NAN_B]
    assert sh.as_bits(va[2]) == sh.as_bits(x[2])


@pytest.mark.semantics("SEM-SORT-5")
def test_sort_refusals():
    def f(x, d):
        return ops.sort(x, d)
    with pytest.raises(FrontendShapeError, match="bool"):
        sh.run(f, torch.ones(3, dtype=torch.bool), 0)
    with pytest.raises(FrontendShapeError, match="out of range"):
        sh.run(f, torch.ones(3), 1)


# ----------------------------------------------------------------------------- topk


@pytest.mark.semantics("SEM-TOPK-1")
def test_topk_shapes():
    def f(x, k, d, largest):
        return ops.topk(x, k, d, largest)
    x = torch.tensor([[3, 1, 3], [0, 5, 5]])
    v, i = sh.run(f, x, 2, 1, False)
    assert v.dtype == torch.int64 and v.tolist() == [[1, 3], [0, 5]] and i.tolist() == [[1, 0], [0, 1]]
    v, i = sh.run(f, x, 0, 1, True)
    assert v.shape == (2, 0) and i.shape == (2, 0)
    v, i = sh.run(f, sh.seeded(4, 3), 4, 0, True)
    assert v.shape == (4, 3)


@pytest.mark.semantics("SEM-TOPK-2", "SEM-TOPK-3")
def test_topk_is_prefix_of_stable_sort_reference():
    x = _order_input()
    va, ia, vd, idd, tl, til, ts, tis = sh.run(order_ops, x)[:8]
    assert torch.equal(til, idd[:, :3]) and torch.equal(tis, ia[:, :3])
    assert _bits_equal(tl, vd[:, :3]) and _bits_equal(ts, va[:, :3])
    assert til[0].tolist() == [0, 2, 5] and tis[0].tolist() == [3, 1, 4]
    assert til[1].tolist()[:2] == [0, 2]                      # NaN is the largest
    nan_row = torch.tensor([[NAN, 1.0, NAN, 0.0]])
    def f(x):
        return ops.topk(x, 3, -1, False)
    v, i = sh.run(f, nan_row)
    assert i.tolist() == [[3, 1, 0]]                          # largest=False: NaN only when k reaches it


@pytest.mark.semantics("SEM-TOPK-5")
def test_topk_refusals():
    def f(x, k):
        return ops.topk(x, k)
    with pytest.raises(FrontendShapeError, match="larger than"):
        sh.run(f, torch.ones(3), 4)
    with pytest.raises(FrontendShapeError, match="non negative"):
        sh.run(f, torch.ones(3), -1)
    with pytest.raises(FrontendShapeError, match="bool"):
        sh.run(f, torch.ones(3, dtype=torch.bool), 1)
    with pytest.raises(UnsupportedConstructError, match="symbolic dim"):
        def g(x: Tensor["B", 5]):
            return ops.topk(x, 1, 0)
        truestar.native(g)


@pytest.mark.semantics("SEM-TOPK-6")
def test_topk_eager_matches_compiled_on_ties():
    x = torch.tensor([[-0.0, 0.0, -0.0, 0.0]])
    def f(x):
        return ops.topk(x, 2, -1, True)
    native = sh.run(f, x)
    eager = f(x)
    assert torch.equal(eager[1], native[1])


# ----------------------------------------------------------------------------- data movement (exact copies)


def movement(x, i2, j, ids, pos, src, m):
    return (
        ops.reshape(x, [3, 8]), x.reshape(-1), ops.permute(x, [1, 0]), ops.transpose(x, 0, -1), x.T,
        ops.flip(x, [0, 1]), ops.flip(x, 1),
        x[1], x[-1, 1:5:2], x[:, -2:], x[None, 2, ..., None], x[:, 2:1],
        ops.cat([x, x[:1]], dim=0), ops.cat([x, x], dim=-1),
        ops.gather(x, 1, i2), ops.index_select(x, 0, j), ops.index_select(x, 1, j), ops.embedding(x, ids),
        ops.index_copy(x, 0, pos, src), ops.repeat_interleave(x, 2, 1), ops.repeat_interleave(x, 3, 0),
        ops.chunk(x, 4, 1)[0], ops.chunk(x, 4, 1)[2], ops.split(x, [1, 3], 0)[1], ops.split(x, 4, 1)[1],
        ops.masked_fill(x, m, -2.5),
    )


def _movement_inputs():
    x = _special_grid()
    i2 = torch.tensor([[5, 0, 4], [1, 1, 2], [3, 5, 0], [4, 2, 2]])
    j = torch.tensor([3, -1, 0, 0])
    ids = torch.tensor([[2, 0], [-4, 3]])
    pos = torch.tensor([2, -4])
    src = _f32([NAN_B, 0x80000000, 0x00000002, 0xFF800000, 0x7F7FFFFF, NAN_A] * 2).reshape(2, 6)
    m = torch.tensor([True, False, False, True, False, True])
    return x, i2, j, ids, pos, src, m


def _movement_eager(x, i2, j, ids, pos, src, m):
    jj = j % 6
    return (
        x.reshape(3, 8), x.reshape(-1), x.permute(1, 0), x.transpose(0, -1), x.T,
        torch.flip(x, [0, 1]), torch.flip(x, [1]),
        x[1], x[-1, 1:5:2], x[:, -2:], x[None, 2, ..., None], x[:, 2:1],
        torch.cat([x, x[:1]], 0), torch.cat([x, x], -1),
        torch.gather(x, 1, i2), torch.index_select(x, 0, j % 4), torch.index_select(x, 1, jj),
        torch.nn.functional.embedding(ids % 4, x),
        torch.index_copy(x, 0, pos % 4, src), torch.repeat_interleave(x, 2, 1), torch.repeat_interleave(x, 3, 0),
        torch.chunk(x, 4, 1)[0], torch.chunk(x, 4, 1)[2], torch.split(x, [1, 3], 0)[1], torch.split(x, 4, 1)[1],
        torch.where(m, torch.tensor(-2.5), x),
    )


# positions in movement()'s outputs of the ops lowered to a Truestar kernel: flip, cat, masked_fill
KERNEL_MOVES = (5, 6, 12, 13, 25)


def _canonical_nan(t: torch.Tensor) -> torch.Tensor:
    bits = t.contiguous().view(torch.int32).clone()
    bits[torch.isnan(t)] = 0x7FC00000
    return bits.view(torch.float32)


@pytest.mark.semantics("SEM-INDEXING-1", "SEM-RESHAPE-1", "SEM-PERMUTE-1", "SEM-TRANSPOSE-1", "SEM-FLIP-1",
                       "SEM-SUBSCRIPT-1", "SEM-SUBSCRIPT-2", "SEM-SUBSCRIPT-3", "SEM-CAT-1", "SEM-GATHER-1",
                       "SEM-INDEX_SELECT-1", "SEM-EMBEDDING-1", "SEM-INDEX_COPY-1", "SEM-REPEAT_INTERLEAVE-1",
                       "SEM-CHUNK-1", "SEM-SPLIT-1", "SEM-MASKED_FILL-1", "SEM-MASKED_FILL-3")
def test_movement_bit_exact_reference_and_cpu():
    ins = _movement_inputs()
    want = _movement_eager(*ins)
    ref = sh.run(movement, *ins)
    for k, (r, w) in enumerate(zip(ref, want)):
        assert _bits_equal(r.float(), w), k          # float64 reference: the same values (exact in f64)
    f = sh.native(movement, *ins, executor="cpu")
    got, again = f(*ins), f(*ins)
    for k, (g, w, a) in enumerate(zip(got, want, again)):
        # compiled float32: bit for bit; a kernel op stores the canonical NaN, the others keep payloads
        assert _bits_equal(g, _canonical_nan(w) if k in KERNEL_MOVES else w), k
        assert _bits_equal(g, a), k
    assert sum(1 for k in KERNEL_MOVES for u in sh.as_bits(got[k]) if u == 0x7FC00000) == 13
    assert NAN_A in sh.as_bits(got[0]) and NAN_B in sh.as_bits(got[14]) and NAN_B in sh.as_bits(got[18])
    assert torch.equal(ins[0].view(torch.int32), _special_grid().view(torch.int32))   # inputs unchanged
    sh.golden("movement/specials", *got)


@pytest.mark.semantics("SEM-INDEXING-2")
def test_executor_dtype_for_index_ops():
    x64 = torch.tensor([1.0 + 2.0 ** -30, 1.0 + 2.0 ** -23 + 2.0 ** -24, -0.0, 3.0], dtype=torch.float64)
    xi = torch.tensor([5, -7, 0, 9])
    def f(x, xi):
        return ops.flip(x, 0), ops.flip(xi, 0), ops.cat([x, x], 0), ops.flip(xi > 0, 0)
    a, b, c, d = sh.run(f, x64, xi, executor="cpu")
    assert a.dtype == torch.float32 and c.dtype == torch.float32
    assert _bits_equal(a, x64.flip(0).to(torch.float32))       # one round to nearest even, then a copy
    assert b.dtype == torch.int64 and torch.equal(b, xi.flip(0)) and d.dtype == torch.bool
    ra, rb, rc, rd = sh.run(f, x64, xi)
    assert ra.dtype == torch.float64 and torch.equal(ra, x64.flip(0))


# ----------------------------------------------------------------------------- run time index refusals


def _refuse_cases():
    x = torch.arange(12.0).reshape(3, 4)
    def gather(x, i):
        return ops.gather(x, 1, i)
    def isel(x, i):
        return ops.index_select(x, 1, i)
    def emb(x, i):
        return ops.embedding(x, i)
    def icopy(x, i, s):
        return ops.index_copy(x, 0, i, s)
    def dyn(x, i):
        return x[i]
    one = torch.ones(2, 4)
    return [
        ("gather", gather, (x, torch.tensor([[1], [0], [3]])), [(x, torch.tensor([[-1], [0], [1]])),
                                                                  (x, torch.tensor([[4], [0], [1]]))]),
        ("index_select", isel, (x, torch.tensor([3, -4])), [(x, torch.tensor([4, 0])), (x, torch.tensor([-5, 0]))]),
        ("index", emb, (x, torch.tensor([2, -3])), [(x, torch.tensor([3, 0])), (x, torch.tensor([-4, 0]))]),
        ("index_copy", icopy, (x, torch.tensor([2, -3]), one), [(x, torch.tensor([3, 0]), one),
                                                                (x, torch.tensor([1, 1]), one),
                                                                (x, torch.tensor([2, -1]), one)]),
        ("select_dynamic", dyn, (x, torch.tensor(-3)), [(x, torch.tensor(3)), (x, torch.tensor(-4))]),
    ]


@pytest.mark.semantics("SEM-INDEXING-3", "SEM-GATHER-2", "SEM-INDEX_SELECT-2", "SEM-EMBEDDING-2",
                       "SEM-INDEX_COPY-2", "SEM-INDEX_COPY-3", "SEM-SUBSCRIPT-5")
def test_index_window_reference():
    for name, fn, good, bads in _refuse_cases():
        sh.run(fn, *good)                               # the window edges are accepted
        for bad in bads:
            with pytest.raises(IRError):
                sh.run(fn, *bad)


@pytest.mark.semantics("SEM-INDEXING-3", "SEM-GATHER-2", "SEM-INDEX_SELECT-2", "SEM-EMBEDDING-2",
                       "SEM-INDEX_COPY-2", "SEM-INDEX_COPY-3", "SEM-SUBSCRIPT-5")
def test_index_refusal_compiled_cpu_ts504():
    for name, fn, good, bads in _refuse_cases():
        f = sh.native(fn, *good, executor="cpu")
        first = f(*good)
        ref = sh.run(fn, *good)
        assert _bits_equal(first, ref.float()), name
        for bad in bads:
            snapshot = [t.clone() for t in bad]
            with pytest.raises(SentinelError) as ei:
                f(*bad)
            assert ei.value.code == "TS504" and ei.value.op == name, name
            assert "TS504" in str(ei.value)
            assert all(torch.equal(a, b) for a, b in zip(snapshot, bad))     # nothing written into the inputs
        assert _bits_equal(f(*good), first), name                            # the program keeps working


@pytest.mark.semantics("SEM-INDEXING-4")
def test_index_refusal_first_call_is_ts504():
    x = torch.arange(12.0).reshape(3, 4)
    def gather_first_call(x, i):
        return ops.gather(x, 1, i) * 1.0
    with pytest.raises(SentinelError) as ei:
        sh.run(gather_first_call, x, torch.tensor([[-1], [0], [1]]), executor="cpu")
    assert ei.value.code == "TS504" and ei.value.__suppress_context__
    def index_copy_first_call(x, i, s):
        return ops.index_copy(x, 0, i, s) * 1.0
    with pytest.raises(SentinelError):
        sh.run(index_copy_first_call, x, torch.tensor([1, 1]), torch.ones(2, 4), executor="cpu")


# ----------------------------------------------------------------------------- per op argument rules


@pytest.mark.semantics("SEM-GATHER-3")
def test_gather_argument_rules():
    def f(x, i):
        return ops.gather(x, 1, i)
    assert sh.run(f, torch.ones(3, 3), torch.zeros(2, 5, dtype=torch.int64)).shape == (2, 5)
    assert sh.run(f, torch.ones(3, 3), torch.zeros(3, 1, dtype=torch.int32)).shape == (3, 1)
    with pytest.raises(FrontendShapeError, match="larger than the input"):
        sh.run(f, torch.ones(2, 3), torch.zeros(3, 1, dtype=torch.int64))
    with pytest.raises(FrontendShapeError, match="same rank"):
        sh.run(f, torch.ones(3, 3), torch.zeros(3, dtype=torch.int64))
    with pytest.raises(FrontendShapeError, match="int64 or int32"):
        sh.run(f, torch.ones(3, 3), torch.zeros(3, 1))
    with pytest.raises(UnsupportedConstructError, match="boolean mask"):
        sh.run(f, torch.ones(3, 3), torch.zeros(3, 1, dtype=torch.bool))


@pytest.mark.semantics("SEM-INDEX_SELECT-3", "SEM-EMBEDDING-3")
def test_index_select_embedding_argument_rules():
    x = torch.arange(6.0).reshape(3, 2)
    def f(x, i):
        return ops.index_select(x, 0, i)
    assert sh.run(f, x, torch.tensor(2)).tolist() == [[4.0, 5.0]]
    assert sh.run(f, x, torch.zeros(0, dtype=torch.int64)).shape == (0, 2)
    with pytest.raises(FrontendShapeError, match="rank 0 or 1"):
        sh.run(f, x, torch.zeros(2, 2, dtype=torch.int64))
    with pytest.raises(FrontendShapeError, match="int64 or int32"):
        sh.run(f, x, torch.zeros(2))
    def e(w, i):
        return ops.embedding(w, i)
    assert sh.run(e, x, torch.tensor([[2, 0], [1, 1]])).shape == (2, 2, 2)
    assert sh.run(e, x, torch.tensor(1)).tolist() == [2.0, 3.0]
    assert sh.run(e, torch.ones(3, 2, 2), torch.zeros(4, dtype=torch.int64)).shape == (4, 2, 2)
    with pytest.raises(FrontendShapeError, match="int64 or int32"):
        sh.run(e, x, torch.zeros(2))


@pytest.mark.semantics("SEM-INDEX_COPY-4")
def test_index_copy_argument_rules():
    def f(x, i, s):
        return ops.index_copy(x, 0, i, s)
    x = torch.ones(3, 2)
    with pytest.raises(FrontendShapeError, match="dtype"):
        sh.run(f, x, torch.tensor([0]), torch.ones(1, 2, dtype=torch.float64))
    with pytest.raises(FrontendShapeError, match="src must have shape"):
        sh.run(f, x, torch.tensor([0]), torch.ones(2, 2))
    with pytest.raises(FrontendShapeError, match="rank 1"):
        sh.run(f, x, torch.tensor(0), torch.ones(1, 2))
    assert torch.equal(sh.run(f, x, torch.zeros(0, dtype=torch.int64), torch.ones(0, 2)), x.double())


@pytest.mark.semantics("SEM-FLIP-2")
def test_flip_refusals():
    x = torch.ones(2, 3)
    def f(x, d):
        return ops.flip(x, d)
    assert torch.equal(sh.run(f, x, ()), x.double())
    with pytest.raises(FrontendShapeError, match="out of range"):
        sh.run(f, x, (2,))
    with pytest.raises(FrontendShapeError, match="same dim twice"):
        sh.run(f, x, (1, -1))


@pytest.mark.semantics("SEM-RESHAPE-2")
def test_reshape_refusals():
    x = torch.ones(2, 3, 4)
    def f(x, s):
        return ops.reshape(x, s)
    assert sh.run(f, x, 24).shape == (24,)
    assert sh.run(f, x, (0 + 4, -1)).shape == (4, 6)
    for bad, msg in (((-1, -1), "at most one"), ((5, 5), "element count"), ((-1, 5), "cannot infer"),
                     ((0, -1), "cannot infer")):
        with pytest.raises(FrontendShapeError, match=msg):
            sh.run(f, x, bad)


@pytest.mark.semantics("SEM-PERMUTE-2")
def test_permute_refusals():
    x = sh.seeded(2, 3, 4)
    def f(x, d):
        return ops.permute(x, d)
    assert torch.equal(sh.run(f, x, (-1, 0, 1)).float(), x.permute(2, 0, 1))
    for bad in ((0, 0, 1), (1, 0), (3, 0, 1)):
        with pytest.raises(FrontendShapeError):
            sh.run(f, x, bad)


@pytest.mark.semantics("SEM-TRANSPOSE-2")
def test_transpose_rank0_refused():
    def f(x):
        return ops.transpose(x, 0, 0)
    with pytest.raises(FrontendShapeError, match="rank 0"):
        sh.run(f, torch.tensor(1.0))


@pytest.mark.semantics("SEM-TRANSPOSE-3")
def test_transpose_out_of_range_dim_refused():
    def f(x, a, b):
        return ops.transpose(x, a, b)
    with pytest.raises(FrontendShapeError):
        sh.run(f, torch.ones(2, 3, 4), 0, 3)


@pytest.mark.semantics("SEM-CAT-2")
def test_cat_dtype_promotion():
    a = torch.ones(2, 2)
    def f(a, b):
        return ops.cat([a, b])
    cases = [(torch.float64, torch.float64), (torch.int64, torch.float32), (torch.float16, torch.float32),
             (torch.bool, torch.float32)]
    for dt, want in cases:
        assert sh.native(f, a, torch.ones(1, 2, dtype=dt)).program.outputs[0].type.dtype == want
    def g(a, b):
        return ops.cat([a, b])
    h, bf = torch.ones(1, 2, dtype=torch.float16), torch.ones(1, 2, dtype=torch.bfloat16)
    assert sh.native(g, h, bf).program.outputs[0].type.dtype == torch.float32
    i, bo = torch.tensor([[7, -2]]), torch.tensor([[True, False]])
    out = sh.run(g, i, bo)
    assert out.dtype == torch.int64 and out.tolist() == [[7, -2], [1, 0]]
    out = sh.run(g, torch.tensor([[2 ** 53 + 1, 3]]), torch.tensor([[0.5, 1.0]], dtype=torch.float64))
    assert out.dtype == torch.float64 and out[0, 0].item() == float(2 ** 53)    # int64 to float64: RNE


@pytest.mark.semantics("SEM-CAT-3")
def test_cat_refusals_and_edges():
    a = torch.ones(2, 2)
    def f(a, b, d):
        return ops.cat([a, b], dim=d)
    assert sh.run(f, a, torch.ones(0, 2), 0).shape == (2, 2)
    with pytest.raises(FrontendShapeError, match="does not match"):
        sh.run(f, a, torch.ones(1, 3), 0)
    with pytest.raises(FrontendShapeError, match="does not match"):
        sh.run(f, a, torch.ones(2), 0)
    with pytest.raises(FrontendShapeError, match="out of range"):
        sh.run(f, a, a, 2)
    def g(a):
        return ops.cat(a)
    with pytest.raises(FrontendError, match="list or tuple of tensors"):
        sh.run(g, a)


@pytest.mark.semantics("SEM-REPEAT_INTERLEAVE-2")
def test_repeat_interleave_edges():
    x = sh.seeded(2, 3)
    def f(x, r, d):
        return ops.repeat_interleave(x, r, d)
    assert sh.run(f, x, 0, 1).shape == (2, 0)
    assert torch.equal(sh.run(f, x, 1, 1).float(), x)
    with pytest.raises(FrontendShapeError):
        sh.run(f, x, -1, 1)
    with pytest.raises(FrontendShapeError, match="out of range"):
        sh.run(f, x, 2, 2)


@pytest.mark.semantics("SEM-CHUNK-2", "SEM-SPLIT-2")
def test_chunk_split_piece_sizes():
    def ch(x, n):
        return ops.chunk(x, n, 0)
    def sp(x, s):
        return ops.split(x, s, 0)
    def pieces(r):
        return r if isinstance(r, tuple) else (r,)
    for size in (1, 4, 5, 6, 7):
        x = torch.arange(float(size))
        for n in (1, 2, 3, 4, 5):
            got = [t.shape[0] for t in pieces(sh.run(ch, x, n))]
            assert got == [t.shape[0] for t in torch.chunk(x, n)], (size, n)
            got = [t.shape[0] for t in pieces(sh.run(sp, x, n))]
            assert got == [t.shape[0] for t in torch.split(x, n)], (size, n)
    x = torch.arange(4.0)
    assert [t.tolist() for t in sh.run(sp, x, (0, 3, 1))] == [[], [0.0, 1.0, 2.0], [3.0]]
    with pytest.raises(FrontendShapeError, match="do not add up"):
        sh.run(sp, x, (1, 2))


@pytest.mark.semantics("SEM-CHUNK-3", "SEM-SPLIT-3", "SEM-ARANGE-5", "SEM-FULL-5")
def test_bad_static_arguments_are_named_refusals():
    x = torch.ones(4)
    def ch(x, n):
        return ops.chunk(x, n, 0)
    def sp(x, s):
        return ops.split(x, s, 0)
    def ar(x, s, e, st, dt):
        return ops.arange(s, e, st, dt)
    def fu(x, v, dt):
        return ops.full((2,), v, dt)
    calls = [(ch, (x, 0)), (sp, (x, 0)), (ar, (x, 5, 0, 1, "i64")), (ar, (x, 0, 2, 1, "bool")),
             (fu, (x, 2 ** 63, "i64")), (fu, (x, 2 ** 31, "i32"))]
    for fn, args in calls:
        with pytest.raises(IRError):
            sh.run(fn, *args)


@pytest.mark.semantics("SEM-CHUNK-4")
def test_chunk_of_empty_dim_piece_count():
    def ch(x):
        return ops.chunk(x, 2, 0)
    got = sh.run(ch, torch.ones(0))
    assert isinstance(got, tuple) and len(got) == len(torch.chunk(torch.ones(0), 2)) == 2


# ----------------------------------------------------------------------------- masked_fill


@pytest.mark.semantics("SEM-MASKED_FILL-2")
def test_masked_fill_mask_and_value_forms():
    x = sh.seeded(2, 4)
    m = torch.tensor([True, False, True, False])
    def f(x, m, v):
        return ops.masked_fill(x, m, v)
    want = x.double().masked_fill(m, 7.0)
    assert torch.equal(sh.run(f, x, torch.tensor([1, 0, 2, 0]), 7.0), want)          # nonzero is True
    assert torch.equal(sh.run(f, x, torch.tensor([0.5, 0.0, -1.0, 0.0]), 7.0), want)
    assert sh.run(f, torch.ones(4), torch.ones(2, 4, dtype=torch.bool), 7.0).shape == (2, 4)   # broadcast
    with pytest.raises(FrontendShapeError, match="broadcast"):
        sh.run(f, x, torch.ones(3, dtype=torch.bool), 7.0)
    def g(x, m, v):
        return ops.masked_fill(x, m, v)
    assert torch.equal(sh.run(g, x, m, torch.tensor(5.0)), x.double().masked_fill(m, 5.0))
    out = sh.run(f, x, m, NAN)
    assert torch.isnan(out[:, 0]).all() and torch.equal(out[:, 1], x[:, 1].double())
    out = sh.run(f, torch.zeros(4), m, -0.0)
    assert sh.as_bits(out) == [1 << 63, 0, 1 << 63, 0]


@pytest.mark.semantics("SEM-MASKED_FILL-4")
def test_masked_fill_keeps_dtype_of_x():
    m = torch.tensor([True, False, True, False])
    def f(x, m, v):
        return ops.masked_fill(x, m, v)
    out = sh.run(f, torch.arange(4), m, 1.5)
    assert out.dtype == torch.int64 and out.tolist() == torch.arange(4).masked_fill(m, 1.5).tolist()


# ----------------------------------------------------------------------------- Python indexing


@pytest.mark.semantics("SEM-SUBSCRIPT-1", "SEM-SUBSCRIPT-2", "SEM-SUBSCRIPT-3")
def test_subscript_forms_match_python_rules():
    x = torch.arange(24.0).reshape(2, 3, 4)
    forms = {
        "x[1]": lambda t: t[1], "x[-1, :, 1:3]": lambda t: t[-1, :, 1:3], "x[:, ::2, -3:]": lambda t: t[:, ::2, -3:],
        "x[..., 1]": lambda t: t[..., 1], "x[None, 0, :, None]": lambda t: t[None, 0, :, None],
        "x[:, 1:100]": lambda t: t[:, 1:100], "x[:, -100:2]": lambda t: t[:, -100:2], "x[:, 1:2:5]": lambda t: t[:, 1:2:5],
        "x[:, :, 0:0]": lambda t: t[:, :, 0:0], "x[0, -3]": lambda t: t[0, -3], "x.T": lambda t: t.permute(2, 1, 0),
    }
    def a(x):
        return x[1], x[-1, :, 1:3], x[:, ::2, -3:], x[..., 1], x[None, 0, :, None]
    def b(x):
        return x[:, 1:100], x[:, -100:2], x[:, 1:2:5], x[:, :, 0:0], x[0, -3], x.T
    got = list(sh.run(a, x)) + list(sh.run(b, x))
    for (name, fn), g in zip(forms.items(), got):
        assert torch.equal(g, fn(x).double()), name


@pytest.mark.semantics("SEM-SUBSCRIPT-4")
def test_subscript_refusals():
    x = torch.arange(24.0).reshape(2, 3, 4)
    def oob(x):
        return x[2]
    def oobneg(x):
        return x[0, -4]
    def negstep(x):
        return x[:, ::-1]
    def zstep(x):
        return x[::0]
    def many(x):
        return x[0, 0, 0, 0]
    def boolidx(x):
        return x[True]
    def listidx(x):
        return x[[0, 1]]
    def floatidx(x):
        return x[1.0]
    for fn, cls, msg in ((oob, FrontendShapeError, "out of range"), (oobneg, FrontendShapeError, "out of range"),
                         (negstep, FrontendShapeError, "step must be positive"),
                         (zstep, FrontendShapeError, "step must be positive"),
                         (many, FrontendShapeError, "too many indices"),
                         (boolidx, UnsupportedConstructError, "boolean"), (listidx, UnsupportedConstructError, "list"),
                         (floatidx, UnsupportedConstructError, "float")):
        with pytest.raises(cls, match=msg):
            sh.run(fn, x)
    def tidx(x, i):
        return x[i]
    for bad in (torch.tensor([1, 0]), torch.tensor(1.0), torch.tensor(True)):
        with pytest.raises(FrontendShapeError, match="integer scalar"):
            sh.run(tidx, x, bad)
    def tbound(x, i):
        return x[i:]
    with pytest.raises(UnsupportedConstructError, match="tensor bounds"):
        sh.run(tbound, x, torch.tensor(1))


@pytest.mark.semantics("SEM-SUBSCRIPT-5")
def test_subscript_tensor_scalar_index():
    x = torch.arange(24.0).reshape(2, 3, 4)
    def f(x, i):
        return x[:, i]
    for v in (-3, -1, 0, 2):
        for dt in (torch.int64, torch.int32):
            assert torch.equal(sh.run(f, x, torch.tensor(v, dtype=dt)), x[:, v].double())


@pytest.mark.semantics("SEM-SUBSCRIPT-6")
def test_subscript_two_ellipsis_refused():
    def f(x):
        return x[0, ..., 0, ...]
    with pytest.raises(IRError):
        sh.run(f, torch.ones(2, 3, 4))


# ----------------------------------------------------------------------------- creation


def creation(x):
    return (
        ops.full((3,), 0.1), ops.full((2,), 2 ** 24 + 1), ops.full((2,), 1e-46), ops.full((2,), -1e-46),
        ops.full((2,), -0.0), ops.full((2,), INF), ops.full((2,), NAN), ops.full(2, 3.4028235e38),
        ops.full((2,), 1.4e-45), ops.full((2,), 7, "i32"), ops.full((2,), True, "bool"), ops.full((2,), 0.1, "f16"),
        ops.zeros((2, 3)), ops.ones(2, "i64"), ops.zeros(2, "bool"), ops.zeros_like(x), ops.ones_like(x),
        ops.full_like(x, 1.0 / 3.0), ops.full((0, 3), 1.0),
        ops.arange(0, 1, 0.1, "f32"), ops.arange(16777215, 16777220, 1, "f32"), ops.arange(5, 0, -2),
        ops.arange(4, dtype="i32"), ops.arange(-1.5, 1.0, 0.75, "f32"), ops.arange(3, 3),
    )


@pytest.mark.semantics("SEM-FULL-1", "SEM-FULL_LIKE-1", "SEM-ARANGE-1")
def test_creation_reference_values_and_dtypes():
    x = torch.tensor([NAN, -0.0, 5.0])
    ref = sh.run(creation, x)
    assert ref[0].dtype == torch.float64 and ref[0].tolist() == [0.1] * 3          # the exact Python number
    assert ref[1].tolist() == [2.0 ** 24 + 1] * 2 and ref[2].tolist() == [1e-46] * 2
    assert ref[11].dtype == torch.float64 and ref[11].tolist() == [0.1, 0.1]        # declared f16: still exact
    assert ref[9].dtype == torch.int32 and ref[10].dtype == torch.bool and ref[13].dtype == torch.int64
    assert ref[14].tolist() == [False, False] and ref[15].tolist() == [0.0] * 3 and ref[16].tolist() == [1.0] * 3
    assert ref[17].tolist() == [1.0 / 3.0] * 3 and ref[18].shape == (0, 3)
    assert ref[19].tolist() == torch.arange(0, 1, 0.1, dtype=torch.float64).tolist() and len(ref[19]) == 10
    assert ref[21].tolist() == [5, 3, 1] and ref[21].dtype == torch.int64
    assert ref[22].dtype == torch.int32 and ref[22].tolist() == [0, 1, 2, 3]
    assert ref[23].tolist() == [-1.5, -0.75, 0.0, 0.75] and ref[24].shape == (0,)
    def ints(x, s, e, st):
        return ops.arange(s, e, st, "i64")
    assert sh.run(ints, x, -2.5, 2, 1.25).tolist() == torch.arange(-2.5, 2, 1.25, dtype=torch.int64).tolist()
    def zl(x):
        return ops.zeros_like(x), ops.full_like(x, -1.5), ops.full_like(x > 0, 0.5)
    z, f, b = sh.run(zl, torch.tensor([3, -4], dtype=torch.int32))
    assert z.dtype == torch.int32 and f.dtype == torch.int32 and f.tolist() == [-1, -1]
    assert b.dtype == torch.bool and b.tolist() == [True, True]


@pytest.mark.semantics("SEM-FULL-2", "SEM-FULL-3", "SEM-FULL_LIKE-2", "SEM-ARANGE-2")
def test_creation_compiled_cpu_rounds_once():
    x = torch.tensor([NAN, -0.0, 5.0])
    f = sh.native(creation, x, executor="cpu")
    got, again = f(x), f(x)
    ref = sh.run(creation, x)
    for k, (g, r, a) in enumerate(zip(got, ref, again)):
        assert _bits_equal(g, a), k
        if r.dtype.is_floating_point:
            assert g.dtype == torch.float32, k
            assert _bits_equal(g, r.to(torch.float32)), k                       # one RNE rounding of f64
        else:
            assert torch.equal(g, r), k
    assert sh.as_bits(got[1]) == [0x4B800000] * 2                              # 2**24 + 1 ties to even
    assert sh.as_bits(got[2]) == [0, 0] and sh.as_bits(got[3]) == [0x80000000] * 2   # underflow keeps sign
    assert sh.as_bits(got[4]) == [0x80000000] * 2 and sh.as_bits(got[8]) == [1, 1]
    assert torch.isinf(got[5]).all() and torch.isnan(got[6]).all()
    assert got[20].tolist() == [16777215.0, 16777216.0, 16777216.0, 16777218.0, 16777220.0]
    assert got[15].tolist() == [0.0, 0.0, 0.0]                                 # x's NaN is not read
    sh.golden("creation/f32", *got)


@pytest.mark.semantics("SEM-FULL-3", "SEM-ARANGE-2")
def test_creation_compiled_16_bit_rounds_once():
    x = torch.ones(3)
    def small(x):
        return (ops.full((3,), 0.1, "f16"), ops.full((2,), 2049.0), ops.full((2,), 1e-8), ops.arange(0, 1, 0.1, "f32"),
                ops.arange(2040, 2052, 1, "f32"), ops.full_like(x, 1.0 / 3.0))
    ref = sh.run(small, x)
    for name, dt in (("cpu16", torch.float16), ("cpubf16", torch.bfloat16)):
        got = sh.run(small, x, executor=name)
        for k, (g, r) in enumerate(zip(got, ref)):
            assert g.dtype == dt and _bits_equal(g, r.to(dt)), (name, k)
    got16 = sh.run(small, x, executor="cpu16")
    assert got16[1].tolist() == [2048.0, 2048.0]                                # tie to even in float16


@pytest.mark.semantics("SEM-FULL-4")
def test_full_refusals():
    x = torch.ones(1)
    def fu(x, v, dt):
        return ops.full((2,), v, dt)
    for v, dt in ((1.5, "i64"), (2.0, "i64"), (0.5, "bool"), (1.0, "i32")):
        with pytest.raises(FrontendError, match="does not fit") as ei:
            sh.run(fu, x, v, dt)
        assert ei.value.code == "type_error"
    assert sh.run(fu, x, 2, "bool").tolist() == [True, True]
    assert sh.run(fu, x, 3, torch.int16).dtype == torch.int16


@pytest.mark.semantics("SEM-FULL-6")
def test_full_beyond_range_saturates():
    x = torch.ones(4)
    m = torch.tensor([True, False, True, False])
    def f(x, m):
        return ops.full((2,), 1e39), ops.masked_fill(x, m, -1e39)
    a, b = sh.run(f, x, m, executor="cpu")
    big = torch.finfo(torch.float32).max
    assert a.tolist() == [big, big] and b.tolist() == [-big, 1.0, -big, 1.0]


@pytest.mark.semantics("SEM-ARANGE-3")
def test_arange_length_rule():
    x = torch.ones(1)
    def ar(x, s, e, st):
        return ops.arange(s, e, st, "f32")
    for s, e, st in ((0, 1, 0.1), (0, 1, 0.3), (1, 0, -0.25), (0.5, 3, 1), (-3, 3, 2.5), (0, 10, 3), (2, 2, 1)):
        n = sh.run(ar, x, s, e, st).shape[0]
        assert n == max(0, math.ceil((e - s) / st)) == torch.arange(s, e, st, dtype=torch.float64).shape[0]


@pytest.mark.semantics("SEM-ARANGE-4")
def test_arange_step_zero_refused():
    def ar(x, st):
        return ops.arange(0, 5, st)
    with pytest.raises(FrontendShapeError, match="step must not be 0"):
        sh.run(ar, torch.ones(1), 0)


@pytest.mark.semantics("SEM-ARANGE-6")
def test_arange_eager_matches_native_for_float_steps():
    def f(x):
        return ops.arange(0.5, 2, 0.5, "f32")
    native = sh.run(f, torch.ones(1))
    assert f(torch.ones(1)).tolist() == native.tolist() == [0.5, 1.0, 1.5]
