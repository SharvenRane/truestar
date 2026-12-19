"""The first call check of an order free sum (osum) output: its own proven bound, not the relative
fixed tolerance (verify.osum_bounds, docs/KERNEL_CHECK.md "Order free sums").

A cancelling row (a layer norm output summed over its row, about 1e-6 from terms of size 1) was
refused with a correct osum: relative error 3.4e-4 against the fixed 6e-5, while the error is a few
percent of the osum's proven bound. The bar now scales with the row's top term and length, and still
refuses a dropped term, a term counted twice, a coarser grid and a float32 sum in place of the osum.
"""
import math
import warnings

import numpy as np
import pytest
import torch

from truestar import kernel as K
from truestar.kernel import reference, verify
from truestar.kernel import ordersum as O

W = 4096


def _rows_kernel(n=W, body_mul=False):
    M = K.sym("M")
    x = K.buffer("x", (M, n), "float32")
    w = K.buffer("w", (M, n), "float32")
    i, r = K.axis("i", M), K.axis("r", n)
    body = x[i, r] * w[i, r] if body_mul else x[i, r]
    return K.kernel("osum_rows_bar", [K.output("y", (i,), K.order_free_sum(r, body))])


def _plain_kernel(n=W):
    M = K.sym("M")
    x = K.buffer("x", (M, n), "float32")
    i, r = K.axis("i", M), K.axis("r", n)
    return K.kernel("rows_plain", [K.output("y", (i,), K.reduce_sum(r, x[i, r]))])


def _layer_norm_rows(rows=256, n=W, seed=0):
    """float32 layer norm outputs with one outlier per row (as the referee chain's rows had, largest
    term 35 to 62), cancelled to about 1e-7 per row while the top term sets the osum grid near 2^-33."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, n, generator=g) * 3 + 0.5
    x[:, n // 3] = 180.0
    y = torch.nn.functional.layer_norm(x, (n,), eps=1e-5)
    y64 = y.double()
    y[:, -1] = (y64[:, -1] - y64.sum(1)).float()     # the last term takes the row's residual: sums near 1e-7
    return y.contiguous()


def _check(k, x, out, with_bar=True, w=None):
    inputs = {"x": x.astype(np.float64)}
    if w is not None:
        inputs["w"] = w.astype(np.float64)
    refs = reference.run_reference(k, inputs)
    env = reference.bind_sizes(k, {n: v.shape for n, v in inputs.items()})
    tol = verify.tolerance(k, env)
    ob = (lambda: verify.osum_bounds(k, env, lambda bk: reference.run_reference(bk, inputs))) if with_bar else None
    def mag():
        mk = verify.magnitude_kernel(k, tol)
        return None if mk is None else reference.run_reference(mk, inputs)
    return verify.check_outputs(k, "cpu", {"y": np.asarray(out, np.float64)}, refs, tol, mag, obound=ob)


def test_cancelling_layer_norm_row_sum_was_refused_and_now_passes():
    k = _rows_kernel()
    x = _layer_norm_rows().numpy()
    out = O.order_free_sum_numpy(x, axis=1)
    with pytest.raises(verify.KernelMismatchError):
        _check(k, x, out, with_bar=False)       # the old bar: relative to a near zero result
    verify._OSUM_WARNED.clear()
    with pytest.warns(verify.OsumCancellationWarning,
                      match=r"\[TS212\] kernel 'osum_rows_bar'.*output y row \[\d+\].*proven bound.*condition number"):
        _check(k, x, out)                        # the osum's own bound, never silent
    with warnings.catch_warnings():
        warnings.simplefilter("error", verify.OsumCancellationWarning)
        _check(k, x, out)                        # once per kernel


def test_a_correct_osum_that_passes_the_fixed_tolerance_does_not_warn():
    k = _rows_kernel()
    x = (torch.rand(16, W, generator=torch.Generator().manual_seed(7)) + 0.5).numpy()
    verify._OSUM_WARNED.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", verify.OsumCancellationWarning)
        _check(k, x, O.order_free_sum_numpy(x, axis=1))


def test_compiled_order_free_row_sum_of_a_layer_norm_passes_its_first_call_with_ts212():
    x = _layer_norm_rows(rows=128, seed=1)
    verify._OSUM_WARNED.clear()
    fn = K.compile(_plain_kernel(), "cpu", deterministic=True, math="round_once", order_free=True)
    with pytest.warns(verify.OsumCancellationWarning, match="TS212"):
        y = fn(x=x)
    assert torch.equal(y.view(torch.int32), O.order_free_sum(x, 1).view(torch.int32))


def test_bound_is_the_documented_osum_bound_plus_the_reference_slack():
    k = _rows_kernel()
    x = _layer_norm_rows(rows=8, seed=2)
    env = {"M": 8}
    b = verify.osum_bounds(k, env, lambda bk: reference.run_reference(bk, {"x": x.numpy().astype(np.float64)}))["y"]
    doc = O.error_bound(x, 1).numpy()
    a = np.abs(x.numpy().astype(np.float64)).sum(1)
    g = (W - 1) * 2.0 ** -53
    g = g / (1 - g)
    assert np.allclose(b, doc + g * a / (1 - g), rtol=1e-12, atol=0)
    # the slack of the float64 reference is a small part at this width
    assert np.all(g * a / (1 - g) < 0.5 * doc)


def _seeded(x):
    xs = x.copy()
    j = W // 2
    drop = xs.copy()
    drop[:, j] = 0
    twice = xs.copy()
    twice[:, j] *= 2
    seq = np.zeros(xs.shape[0], np.float32)
    for c in range(W):
        seq = (seq + xs[:, c]).astype(np.float32)

    def grid(bits):
        a = np.abs(xs.astype(np.float64)).max(1).astype(np.float32)
        emax = np.maximum((a.view(np.int32) >> 23) & 0xFF, 1).astype(np.int64)
        L = emax - 126 - bits
        q = np.rint(np.ldexp(xs.astype(np.float64), -L[:, None]))
        return np.ldexp(q.sum(1), L).astype(np.float32)
    return {
        "dropped term": O.order_free_sum_numpy(drop, axis=1),
        "term counted twice": O.order_free_sum_numpy(twice, axis=1),
        "sequential float32 sum": seq,
        "torch float32 sum": torch.from_numpy(xs).sum(1).numpy(),
        "grid 30 bits": grid(30),
        "grid 24 bits": grid(24),
    }


@pytest.mark.parametrize("which", ["dropped term", "term counted twice", "sequential float32 sum",
                                   "torch float32 sum", "grid 30 bits", "grid 24 bits"])
def test_wrong_sums_are_refused(which):
    k = _rows_kernel()
    x = _layer_norm_rows(rows=64, seed=3).numpy()
    with pytest.raises(verify.KernelMismatchError, match="proven bound of its order free sum"):
        _check(k, x, _seeded(x)[which])


def test_within_the_fixed_tolerance_but_over_the_osum_bound_is_refused():
    # rows that do not cancel: a relative error of 1e-6 passes the fixed 6e-5, and is far over the osum bound
    k = _rows_kernel()
    g = torch.Generator().manual_seed(4)
    x = (torch.rand(32, W, generator=g) + 0.5).numpy()
    good = O.order_free_sum_numpy(x, axis=1)
    _check(k, x, good)
    sign = np.where(np.arange(good.size) % 2 == 0, 1.0, -1.0)
    off = (good.astype(np.float64) * (1 + 1e-6 * sign)).astype(np.float32)
    _check(k, x, off, with_bar=False)            # the fixed tolerance alone passes it
    with pytest.raises(verify.KernelMismatchError, match="proven bound"):
        _check(k, x, off)


def test_product_terms_and_special_rows():
    k = _rows_kernel(n=700, body_mul=True)
    rows = []
    g = torch.Generator().manual_seed(5)
    for s in (1.0, 1e-30, 1e20):
        a = torch.randn(700, generator=g) * s
        rows.append(torch.cat([a[:350], -a[:350]]) + torch.randn(700, generator=g) * s * 1e-3)
    x = torch.stack(rows + [torch.randn(700, generator=g)]).numpy()
    x[3, 5] = np.inf
    w = (torch.rand(x.shape, generator=g) + 0.5).numpy()
    out = O.order_free_sum(torch.from_numpy(x) * torch.from_numpy(w), 1).numpy()
    _check(k, x, out, w=w)
    bad = out.copy()
    bad[0] += np.float32(1e-3)
    with pytest.raises(verify.KernelMismatchError):
        _check(k, x, bad, w=w)
    worse = out.copy()
    worse[3] = 1.0                       # an infinity lost: compare's verdict stays
    with pytest.raises(verify.KernelMismatchError):
        _check(k, x, worse, w=w)


def test_only_one_osum_outputs_take_the_bar():
    M = K.sym("M")
    x = K.buffer("x", (M, 64), "float32")
    i, r = K.axis("i", M), K.axis("r", 64)
    one = K.kernel("a", [K.output("y", (i,), K.order_free_sum(r, x[i, r]))])
    plain = K.kernel("b", [K.output("y", (i,), K.reduce_sum(r, x[i, r]))])
    computed = K.kernel("c", [K.output("y", (i,), K.order_free_sum(r, K.exp(x[i, r])))])
    assert [o.name for o in verify.osum_bound_outputs(one)] == ["y"]
    assert verify.osum_bound_outputs(plain) == [] and verify.osum_bound_kernel(plain) is None
    assert verify.osum_bound_outputs(computed) == []
    assert math.isfinite(verify.osum_bounds(one, {"M": 2}, lambda bk: reference.run_reference(
        bk, {"x": np.ones((2, 64))}))["y"][0])
