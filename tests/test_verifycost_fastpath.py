"""The finite value fast paths of the size check and of the lean test give the verdicts and the
statistics of the element by element paths (scripts/verifycost_corpus.py runs the same comparison on
the outputs of real training steps)."""

import math

import numpy as np
import pytest
import torch

from truestar import bias as B
from truestar.kernel import verify as V


def _masked_compare(monkeypatch, *a):
    monkeypatch.setattr(V, "_compare_finite", lambda *x, **k: None)
    try:
        return V.compare_numpy(*a)
    finally:
        monkeypatch.undo()


def _same_lean(a, b):
    assert a.n == b.n and a.biased == b.biased
    for x, y in zip(a.leans, b.leans):
        assert (x.direction, x.groups, x.grouping) == (y.direction, y.groups, y.grouping)
        assert x.mean == pytest.approx(y.mean, rel=1e-12, abs=1e-12 * a.floor)
        assert math.log10(max(x.p, 1e-300)) == pytest.approx(math.log10(max(y.p, 1e-300)), abs=1e-9)


SHAPES = [(64,), (1, 1, 64), (8, 1, 33), (4, 6, 5), (2, 3, 1, 7)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("lean", [0.0, 0.5, 2.0, 10.0])
def test_lean_fast_path_matches_the_masked_path(shape, lean):
    g = np.random.default_rng(len(shape) * 100 + int(lean * 10))
    ref = g.standard_normal(shape)
    floor = 2e-5 / 64
    out = ref + 2e-6 * g.standard_normal(shape) * np.abs(ref) + lean * floor * np.maximum(np.abs(ref), 0.1)
    nd = len(shape)
    for groupings in (None, [tuple(range(nd))], [(0,)], [(nd - 1,), (0, nd - 1)]):
        fast = B.lean_test("y", out, ref, floor, 2.0, groupings, min_groups=2)
        slow = B._lean_test_masked("y", out, ref, floor, 2.0, groupings, min_groups=2)
        _same_lean(fast, slow)
    if lean in (0.0, 10.0) and ref.size >= 64:   # planted at 10 effect floors: fires; none: does not
        assert B.lean_test("y", out, ref, floor, 2.0).biased == (lean == 10.0)


def test_size_one_dims_tie_to_the_first_grouping():
    """(0, 1, 2) and (1, 2) are one partition when dim 0 has size 1: the masked path finds bit
    equal statistics and keeps the first; the fast path must name the same one."""
    g = np.random.default_rng(3)
    ref = g.standard_normal((1, 1, 64))
    out = ref * (1 + 3e-6)
    for groupings in ([(0, 1, 2), (1, 2)], [(1, 2), (2,)], None):
        a = B.lean_test("y", out, ref, 3e-7, 2.0, groupings, min_groups=2)
        b = B._lean_test_masked("y", out, ref, 3e-7, 2.0, groupings, min_groups=2)
        assert [l.grouping for l in a.leans] == [l.grouping for l in b.leans]


def test_non_finite_values_take_the_masked_path():
    ref = np.linspace(-1, 1, 50)
    out = ref.copy()
    out[3] = ref[3] = np.nan
    ref[7] = out[7] = np.inf
    assert B.normalized_errors(torch.from_numpy(out), torch.from_numpy(ref), 1.0) is None
    a = B.lean_test("y", out, ref, 1e-7, 1.0)
    assert a.n == 48


@pytest.mark.parametrize("floor", [V.FLOOR_ELEMENTWISE, V.FLOOR_REDUCE, V.FLOOR_DEFAULT])
def test_size_check_fast_path_matches_the_masked_path(monkeypatch, floor):
    g = np.random.default_rng(int(floor * 100))
    ref = g.standard_normal((16, 40)) * np.logspace(-4, 0, 40)
    for case in range(5):
        out = ref + 1e-6 * g.standard_normal(ref.shape)
        if case == 1:
            out[3, 5] = ref[3, 5] * (1 + 0.1)        # a wrong element
        if case == 2:
            out[[0, 1]] = out[[1, 0]]                # an indexing bug
        mag = np.abs(ref) * 3 if case == 3 else None
        if case == 4:                                # |worst| equal on both sides: first index wins
            out = ref.copy()
            out[2, 2], out[1, 1] = ref[2, 2] + 1e-3, ref[1, 1] - 1e-3
            ref[2, 2] = ref[1, 1] = 1.0
            out[2, 2], out[1, 1] = 1.0 + 1e-3, 1.0 - 1e-3
        a = V.compare_numpy("y", out, ref, 2e-5, floor, mag)
        b = _masked_compare(monkeypatch, "y", out, ref, 2e-5, floor, mag)
        assert (a.ok, a.at, a.detail) == (b.ok, b.at, b.detail)
        assert a.error == pytest.approx(b.error, rel=1e-14)
        c = V.compare_torch("y", torch.from_numpy(out.astype(np.float32)), torch.from_numpy(ref), 2e-5, floor,
                            None if mag is None else torch.from_numpy(mag))
        d = V.compare_numpy("y", out.astype(np.float32), ref, 2e-5, floor, mag)
        assert (c.ok, c.at) == (d.ok, d.at) and c.error == pytest.approx(d.error, rel=1e-14)


def test_size_check_hands_its_errors_to_the_lean_test(monkeypatch):
    """check_outputs computes the normalized errors once per output: the lean test starts from the
    size check's, and a store that leans by 8 effect floors is still refused (TS960)."""
    from truestar.kernel import ir, reference
    n = ir.sym("N")
    x = ir.buffer("x", (n, 64), "float32")
    i, j = ir.axis("i", n), ir.axis("j", 64)
    k = ir.kernel("scale", [ir.output("y", [i, j], x[i, j] * 3.0, "float32")])
    xs = np.random.default_rng(1).standard_normal((64, 64)).astype(np.float32).astype(np.float64)
    refs = reference.run_reference(k, {"x": xs})
    tol = V.tolerance(k, {"N": 64})
    calls = []
    real = B.normalized_errors
    monkeypatch.setattr(B, "normalized_errors", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    good = {"y": refs["y"].astype(np.float32).astype(np.float64)}
    V.check_outputs(k, "test", good, refs, tol)
    assert len(calls) == 1
    lean = {"y": refs["y"] * (1 - 8 * tol / 64)}
    with pytest.raises(V.KernelBiasError, match="TS960"):
        V.check_outputs(k, "test", lean, refs, tol)
