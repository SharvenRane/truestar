"""The binned order free sum (kernel/ordersum.py, docs/ORDER_FREE_SUM.md section "Binned variant"):
one pass, no anchor, a mergeable int64 state, and the exact sum of the float32 terms rounded once."""
import random
import types
from fractions import Fraction

import numpy as np
import pytest
import torch

from truestar import kernel as K
from truestar.codes import CODES
from truestar.kernel import cpu_backend, ir as kir, ordersum as O
from truestar.kernel import triton_backend as tb

CUDA = torch.cuda.is_available()
cuda_only = pytest.mark.skipif(not CUDA, reason="needs a CUDA or ROCm GPU")


def numba_ok():
    try:
        import numba  # noqa: F401
        return True
    except ImportError:
        return False


numba_only = pytest.mark.skipif(not numba_ok(), reason="needs numba")


def bits(t):
    return t.contiguous().view(torch.int32)


def f32(u):
    """float32 tensor from int32 bit patterns."""
    return torch.tensor(u, dtype=torch.int64).to(torch.int32).view(torch.float32)


# ---------------------------------------------------------------- the exact oracle (Fraction only)


def f32_nearest(q: Fraction) -> float:
    """The float32 nearest to the rational q, ties to even, beyond the largest finite value by half
    an ulp or more: infinity (IEEE round to nearest). Fraction arithmetic only."""
    if q == 0:
        return 0.0
    s = -1.0 if q < 0 else 1.0
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    e = max(e, -126)                       # subnormals share the step 2**-149
    ulp = Fraction(2) ** (e - 23)
    t = a / ulp
    f = t.numerator // t.denominator
    r = t - f
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and f % 2 == 1):
        f += 1
    v = f * ulp
    if v >= Fraction(2) ** 128:
        return s * float("inf")
    return s * float(v)


def exact_sum(row) -> Fraction:
    return sum((Fraction(float(v)) for v in row.tolist()), Fraction(0))


def oracle_bits(x):
    """Bits of the correctly rounded exact sum of each finite row of x (2-d)."""
    out = [f32_nearest(exact_sum(r)) for r in x]
    return torch.tensor(out, dtype=torch.float32).view(torch.int32)


def random_rows(seed, rows=40, n=97):
    g = torch.Generator().manual_seed(seed)
    out = []
    for t in range(rows):
        kind = t % 6
        if kind == 0:
            r = torch.randn(n, generator=g)
        elif kind == 1:            # any finite bit pattern
            r = torch.randint(-2 ** 31, 2 ** 31 - 1, (n,), generator=g, dtype=torch.int64).to(torch.int32)
            r = r.view(torch.float32)
        elif kind == 2:            # every exponent, subnormals to 2**127
            r = torch.randn(n, generator=g) * torch.exp2(torch.randint(-149, 127, (n,), generator=g).float())
        elif kind == 3:            # cancelling halves with a tiny rest
            a = torch.randn(n // 2, generator=g) * 1e30
            r = torch.cat([a, -a, torch.randn(n - 2 * (n // 2), generator=g) * 1e-42])
        elif kind == 4:            # near the overflow threshold
            r = torch.full((n,), 3.4e38) * torch.sign(torch.randn(n, generator=g))
        else:                      # small integers times one scale: many exact ties
            r = torch.randint(-5, 6, (n,), generator=g).float() * 2.0 ** -140
        out.append(torch.where(torch.isfinite(r), r, torch.zeros_like(r)))
    return torch.stack(out)


def in_range_rows(seed, rows=12, n=700):
    """random_rows whose total stays inside the float32 range: a compiled kernel's first call
    check takes a total that overflows to infinity for a mismatch with the finite float64 one."""
    x = random_rows(seed, rows=rows, n=n)
    return x[x.double().sum(1).abs() < 3e38]


# ---------------------------------------------------------------- the definition


def test_codes_and_constants_registered():
    assert CODES["TS1082"][1] == "binned_sum_refused"
    assert CODES["TS1083"][1] == "binned_sum_backend_unsupported"
    assert O.BinnedSumError.code == "TS1082" and issubclass(O.BinnedSumError, O.OrderFreeSumError)
    src = cpu_backend.BINNED_SOURCE
    assert f"BS_BINS = {O.BINS}\n" in src and f"BS_WIDTH = {O.STATE_WIDTH}\n" in src
    assert f"BS_MAX_TERMS = {O.BINNED_MAX_TERMS}\n" in src
    assert cpu_backend.BINNED_MAX_TERMS == O.BINNED_MAX_TERMS
    # the headroom lemma behind the limit: n bins of at most 2**32 - 1 plus one carry fit int64
    assert O.BINNED_MAX_TERMS * (2 ** O.BIN_BITS - 1) + 2 ** 31 < 2 ** 63
    # the bins cover every bit of a finite float32 on the 2**-149 grid
    assert O.BINS * O.BIN_BITS >= 277 and (254 - 1) // O.BIN_BITS + 1 == O.BINS - 1


def test_equal_to_the_exact_sum_correctly_rounded():
    for seed in range(3):
        x = random_rows(seed)
        assert torch.equal(bits(O.binned_sum(x, 1)), oracle_bits(x)), seed


def test_numpy_implementation_agrees_on_states_and_bits():
    x = random_rows(7)
    st = O.binned_state(x, 1)
    assert np.array_equal(st.numpy(), O.binned_state_numpy(x.numpy(), 1))
    assert torch.equal(bits(O.binned_finish(st)), torch.from_numpy(O.binned_sum_numpy(x.numpy(), 1)).view(torch.int32))
    xt = x.t().contiguous()             # another axis
    assert torch.equal(bits(O.binned_sum(xt, 0)), bits(O.binned_sum(x, 1)))
    assert np.array_equal(O.binned_sum_numpy(xt.numpy(), 0).view(np.int32), bits(O.binned_sum(x, 1)).numpy())


def test_edge_cases():
    sub = torch.tensor([1e-45, 1e-45, -3e-45, 2.0 ** -127, 2.0 ** -130])      # all subnormal
    spread = torch.tensor([2.0 ** -149, 2.0 ** 127, -(2.0 ** 127), 2.0 ** -149])
    rows = {
        "subnormal": (sub, f32_nearest(exact_sum(sub))),
        "spread": (spread, 2.0 ** -148),                    # 2**127 cancels, the two smallest remain
        "spread_kept": (torch.tensor([2.0 ** 127, 2.0 ** -149]), 2.0 ** 127),
        "cancel": (torch.tensor([3.0, -1.5, -1.5, 1e-30, -1e-30]), 0.0),
        "overflow": (torch.tensor([3.4e38, 3.4e38]), float("inf")),
        "overflow_neg": (torch.tensor([-3.4e38, -3.4e38]), float("-inf")),
        # 2**128 - 2**103 is the largest float32 plus half its ulp: a tie that rounds to infinity,
        # while the sum one 2**-149 below it rounds to the largest finite value
        "tie_to_inf": (torch.tensor([f32(0x7F7FFFFF).item(), 2.0 ** 103]), float("inf")),
        "below_tie": (torch.tensor([f32(0x7F7FFFFF).item(), 2.0 ** 103, -(2.0 ** -149)]), f32(0x7F7FFFFF).item()),
        "back_from_overflow": (torch.tensor([3.4e38, 3.4e38, -3.4e38]), f32_nearest(exact_sum(torch.tensor([3.4e38, 3.4e38, -3.4e38])))),
        "tie_even_down": (torch.tensor([1.0, 2.0 ** -24]), 1.0),
        "tie_even_up": (torch.tensor([1.0 + 2.0 ** -23, 2.0 ** -24]), 1.0 + 2.0 ** -22),
        "sticky": (torch.tensor([1.0, 2.0 ** -24, 2.0 ** -140]), 1.0 + 2.0 ** -23),
    }
    for name, (x, want) in rows.items():
        got = O.binned_sum(x)
        assert bits(got).item() == bits(torch.tensor(want, dtype=torch.float32)).item(), (name, got, want)
        assert O.binned_sum_numpy(x.numpy()).view(np.int32) == bits(got).item(), name
        if np.isfinite(want):
            assert got.item() == f32_nearest(exact_sum(x)), name


def test_special_values_and_signed_zero():
    inf, nan = float("inf"), float("nan")
    cases = [([1.0, nan], "nan"), ([inf, -inf], "nan"), ([inf, 1.0, inf], inf), ([-inf, 3.0], -inf),
             ([nan, inf, -0.0], "nan"), ([-0.0, -0.0], -0.0), ([-0.0, 0.0], 0.0), ([], 0.0),
             ([1.0, -1.0], 0.0), ([-1.0, 1.0, -0.0], 0.0), ([-0.0], -0.0)]
    for terms, want in cases:
        x = torch.tensor(terms, dtype=torch.float32)
        got = O.binned_sum(x)
        npy = O.binned_sum_numpy(x.numpy())
        if want == "nan":
            assert bits(got).item() == 0x7FC00000 and npy.view(np.uint32) == 0x7FC00000, terms
        else:
            w = bits(torch.tensor(want, dtype=torch.float32)).item()
            assert bits(got).item() == w and npy.view(np.int32) == w, terms
    # a -0.0 total follows IEEE here; the anchored sum gives +0.0 (its documented difference)
    assert bits(O.order_free_sum(torch.tensor([-0.0, -0.0]), 0)).item() == 0


def test_permutation_chunking_and_merge_trees_give_the_same_state():
    x = random_rows(11, rows=12, n=301)
    x[3, 5], x[4, 9], x[5, 2], x[5, 8] = float("nan"), float("inf"), float("inf"), float("-inf")
    want_state = O.binned_state(x, 1)
    want = bits(O.binned_finish(want_state))
    rng = random.Random(0)
    for trial in range(40):
        perm = torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(trial))
        xp = x[:, perm]
        cuts = sorted(rng.sample(range(1, x.shape[1]), rng.randint(0, 40)))
        parts = [O.BinnedState.of(c, 1) for c in torch.tensor_split(xp, cuts, dim=1)]
        while len(parts) > 1:                 # a random merge tree
            i = rng.randrange(len(parts) - 1)
            parts[i:i + 2] = [parts[i].merge(parts[i + 1]) if rng.random() < 0.5 else parts[i + 1].merge(parts[i])]
        assert torch.equal(parts[0].t, want_state), trial
        assert torch.equal(bits(parts[0].finish()), want), trial
    for chunks in (1, 2, 3, 7, 64, 300):
        assert torch.equal(bits(O.binned_sum(x, 1, chunks=chunks, perm=torch.randperm(301))), want)
    empty = O.BinnedState.empty((x.shape[0],))
    assert torch.equal(empty.merge(O.BinnedState(want_state)).t, want_state)
    assert torch.equal(bits(empty.finish()), torch.zeros(x.shape[0], dtype=torch.int32))


def test_not_the_anchored_sum():
    """The anchored sum rounds each term to 39 bits below the row's top first, so the two variants
    differ; the binned one gives the exact sum."""
    x = torch.tensor([1.0, -1.0, 2.0 ** -70])
    assert O.order_free_sum(x, 0).item() == 0.0
    assert O.binned_sum(x).item() == 2.0 ** -70
    g = torch.Generator().manual_seed(3)
    a = torch.randn(64, 1000, generator=g) * 2.0 ** 20
    y = torch.cat([a, -a, torch.randn(64, 10, generator=g) * 2.0 ** -30], 1)    # the large terms cancel
    differ = (bits(O.order_free_sum(y, 1)) != bits(O.binned_sum(y, 1))).sum().item()
    assert differ > 0
    assert torch.equal(bits(O.binned_sum(y[:5], 1)), oracle_bits(y[:5]))


def test_count_limit_refused():
    big = torch.zeros(1).expand(O.BINNED_MAX_TERMS + 1)      # a view: no memory is taken
    with pytest.raises(O.BinnedSumError) as e:
        O.binned_state(big)
    assert e.value.code == "TS1082"
    with pytest.raises(O.BinnedSumError):
        O.binned_state_numpy(np.broadcast_to(np.zeros(1, np.float32), (O.BINNED_MAX_TERMS + 1,)))
    a = O.BinnedState.empty((2,))
    a.t[:, O.S_COUNT] = O.BINNED_MAX_TERMS
    one = O.BinnedState.of(torch.ones(2, 1))
    with pytest.raises(O.BinnedSumError):
        a.merge(one)
    with pytest.raises(O.BinnedSumError):
        O.binned_sum(torch.zeros(3, dtype=torch.float16))
    with pytest.raises(O.BinnedSumError):
        O.BinnedState(torch.zeros(3, 5, dtype=torch.int64))


def test_state_at_the_headroom_bound_finishes_exactly():
    """Bins at the largest magnitude the lemma allows still carry and round exactly."""
    n = O.BINNED_MAX_TERMS
    st = torch.zeros(3, O.STATE_WIDTH, dtype=torch.int64)
    st[:, O.S_COUNT] = n
    st[0, :O.BINS] = n * (2 ** 32 - 1)                 # every bin at its bound
    st[1, :O.BINS] = -n * (2 ** 32 - 1)
    st[2, 0], st[2, 1] = n * (2 ** 32 - 1), -n * (2 ** 32 - 1) // 3
    for r in range(3):
        t = sum(int(v) << (32 * j) for j, v in enumerate(st[r, :O.BINS].tolist()))
        want = f32_nearest(Fraction(t, 2 ** 149))
        assert O.binned_finish(st[r]).item() == want, r
        assert O.binned_finish_numpy(st[r].numpy()).item() == want, r


# ---------------------------------------------------------------- kernel IR


def _rowsum(body_mul=False, n=None):
    M = K.sym("M")
    N = K.sym("N") if n is None else n
    x = K.buffer("x", (M, N), "float32")
    w = K.buffer("w", (M, N), "float32")
    i, r = K.axis("i", M), K.axis("r", N)
    body = x[i, r] * w[i, r] if body_mul else x[i, r]
    return K.kernel("bsum_rows", [K.output("y", (i,), K.binned_sum(r, body))])


def _softmax():
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N), "float32")
    i, j = K.axis("i", M), K.axis("j", N)
    return K.kernel("sm", [K.output("y", (i, j), K.softmax_weight(x[i, j], over=j))])


def _colsum():
    """The weight gradient column sum of a linear layer's bias: db[j] = sum_i g[i, j]."""
    M, N = K.sym("M"), K.sym("N")
    g = K.buffer("g", (M, N), "float32")
    i, j = K.axis("i", M), K.axis("j", N)
    return K.kernel("colsum", [K.output("y", (j,), K.reduce_sum(i, g[i, j]))])


def hard_rows(n=600, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = [torch.randn(n, generator=g),
            torch.randn(n, generator=g) * torch.exp2(torch.randint(-149, 120, (n,), generator=g).float()),
            torch.randn(n, generator=g) * 1e-40, torch.randn(n, generator=g) * 3e38,
            torch.full((n,), -0.0), torch.zeros(n)]
    a = torch.randn(n // 2, generator=g) * 1e4
    rows.append(torch.cat([a, -a]))
    sp = torch.randn(4, n, generator=g)
    sp[0, 3] = float("nan")
    sp[1, 5] = float("inf")
    sp[2, 1], sp[2, 7] = float("inf"), float("-inf")
    sp[3, 0] = float("-inf")
    return torch.cat([torch.stack(rows), sp])


def test_ir_op_reference_and_rewrite():
    k = _rowsum()
    assert "bsum[" in repr(k.outputs[0].expr)
    x = hard_rows(n=50)[:6].numpy().astype(np.float32)
    ref = K.run_reference(k, {"x": x})["y"]
    assert np.allclose(ref, x.astype(np.float64).sum(1), equal_nan=True)
    from truestar.kernel.compiler import _order_free_kernel
    k2, note = _order_free_kernel(_softmax(), binned=True)
    assert note == {"applied": True, "sums": 1, "reason": "", "variant": "binned"}
    ops = {r.op for r in k2.reduces()}
    assert "bsum" in ops and "osum" not in ops and "sum" not in ops
    k3, note = _order_free_kernel(_softmax())                 # the anchored default is unchanged
    assert note == {"applied": True, "sums": 1, "reason": ""} and "osum" in {r.op for r in k3.reduces()}
    p = tb.plan(kir.canonicalize(k2)[0])
    assert p.kind == "tile" and not tb.bits_follow_config(p, {"M": 8, "N": 100})


def test_metal_refuses_and_bad_option_refused():
    from truestar.kernel import metal_backend as mb
    with pytest.raises(mb.MetalUnsupported) as e:
        mb.plan(kir.canonicalize(_rowsum())[0])
    assert e.value.code == "TS1083"
    with pytest.raises(O.BinnedSumError) as e:
        K.compile(_softmax(), "cpu", order_free="bins")
    assert e.value.code == "TS1082"


def test_triton_source_generates_and_runs_on_cpu_through_a_torch_tl():
    """The Triton helpers are integer code: run here with a torch stand in for tl, tile by tile
    for several tile widths, they give the definition's state and bits (the GPU tests below run
    the real kernels)."""
    src = tb._bsum_source()
    compile(src, "bsum_source", "exec")

    def _or(x, axis, fn, keep_dims=False):
        r = torch.zeros_like(x.select(axis, 0))
        for i in range(x.shape[axis]):
            r = r | x.select(axis, i)
        return r.unsqueeze(axis) if keep_dims else r

    tl = types.SimpleNamespace(int64=torch.int64, int32=torch.int32,
                               where=lambda c, a, b: torch.where(c, a, b),
                               maximum=lambda a, b: torch.clamp(a, min=b),
                               sum=lambda x, axis, keep_dims=False: x.sum(axis, keepdim=keep_dims),
                               reduce=_or)
    ns = {"tl": tl, "triton": types.SimpleNamespace(jit=lambda f: f), "_ts_or": None}
    exec(src, ns)
    x = torch.cat([hard_rows(n=700, seed=4), random_rows(5, rows=12, n=700)])
    want_state = O.binned_state(x, 1)
    want = bits(O.binned_finish(want_state))
    for bc in (16, 128, 1024):
        acc = None
        for off in range(0, x.shape[1], bc):
            tile = torch.zeros(x.shape[0], bc)
            part = x[:, off:off + bc]
            tile[:, :part.shape[1]] = part            # masked lanes are +0.0, as in the kernel
            r = list(ns["_ts_bs_tile"](tile.view(torch.int32)))
            acc = r if acc is None else [a + b if i < O.BINS + 1 else a | b for i, (a, b) in enumerate(zip(acc, r))]
        assert torch.equal(torch.cat(acc[:O.BINS], 1), want_state[:, :O.BINS]), bc
        out = ns["_ts_bs_finish"](*acc[:O.BINS], acc[O.BINS], acc[O.BINS + 1], x.shape[1])
        assert torch.equal(out.squeeze(1), want), bc
    # the finish alone on states at the headroom bound
    st = torch.randint(-(2 ** 62), 2 ** 62, (64, O.BINS), generator=torch.Generator().manual_seed(1))
    full = torch.cat([st, torch.zeros(64, 5, dtype=torch.int64)], 1)
    full[:, O.S_COUNT] = O.BINNED_MAX_TERMS
    out = ns["_ts_bs_finish"](*[st[:, j:j + 1] for j in range(O.BINS)], torch.zeros(64, 1, dtype=torch.int32),
                              torch.zeros(64, 1, dtype=torch.int32), O.BINNED_MAX_TERMS)
    assert torch.equal(out.squeeze(1), bits(O.binned_finish(full)))


@numba_only
def test_numba_backend_matches_the_definition_bitwise():
    h = hard_rows(n=700, seed=5)
    w = torch.randn(h.shape, generator=torch.Generator().manual_seed(6))
    w[:, :3] = 1.0
    got = K.compile(_rowsum(body_mul=True), "cpu")(x=h, w=w)
    assert torch.equal(bits(got), bits(O.binned_sum(h * w, 1)))
    x = torch.cat([h, in_range_rows(6)])
    got = K.compile(_rowsum(), "cpu")(x=x)
    assert torch.equal(bits(got), bits(O.binned_sum(x, 1)))
    tail = x.shape[0] - h.shape[0]
    assert torch.equal(bits(got[-tail:]), oracle_bits(x[-tail:]))
    got = K.compile(_rowsum(n=700), "cpu")(x=x)        # a static row length
    assert torch.equal(bits(got), bits(O.binned_sum(x, 1)))


@numba_only
def test_numba_binned_softmax_and_column_sum_opt_in():
    X = torch.randn(48, 3000, generator=torch.Generator().manual_seed(3))
    fn = K.compile(_softmax(), "cpu", order_free="binned")
    assert fn.order_free == {"applied": True, "sums": 1, "reason": "", "variant": "binned"}
    full = fn(x=X)
    assert torch.equal(bits(full[5:9]), bits(fn(x=X[5:9])))
    assert torch.allclose(full, torch.softmax(X, 1), rtol=1e-5, atol=1e-7)
    assert "bsum" not in K.compile(_softmax(), "cpu").kernel.to_text()     # default kernel untouched
    G = torch.randn(4096, 33, generator=torch.Generator().manual_seed(4)) * 1e3
    cs = K.compile(_colsum(), "cpu", order_free="binned")
    assert cs.order_free["applied"]
    want = bits(O.binned_sum(G, 0))
    assert torch.equal(bits(cs(g=G)), want)
    perm = torch.randperm(4096, generator=torch.Generator().manual_seed(5))
    assert torch.equal(bits(cs(g=G[perm].contiguous())), want)           # another row order
    assert torch.equal(bits(cs(g=G)), oracle_bits(G.t().contiguous()))


# ---------------------------------------------------------------- GPU (OWED_GPU.md)


@cuda_only
@pytest.mark.parametrize("n", [100, 4096, 9000])
def test_triton_binned_matches_the_definition_for_every_launch_config(n):
    """Every block row count, warp count and tile width gives the definition's bits, on CUDA and on
    ROCm (torch "cuda" there): so both vendors give the same hash."""
    import hashlib
    k = _rowsum(body_mul=True)
    x = torch.cat([hard_rows(n=n, seed=n), in_range_rows(n, n=n)])
    w = torch.randn(x.shape, generator=torch.Generator().manual_seed(n + 1))
    w[hard_rows(n=8).shape[0]:] = 1.0      # products of the wide rows would overflow
    want = bits(O.binned_sum(x * w, 1))
    xc, wc = x.cuda(), w.cuda()
    # BR times the padded row width stays at most 32768 elements (a tile_single launch rule)
    cfgs = ([dict(BR=1, num_warps=4), dict(BR=4, num_warps=8), dict(BR=2, num_warps=2),
             dict(BR=16 if n <= 2048 else 8, num_warps=4)]
            if n <= 4096 else
            [dict(BC=128, num_warps=2), dict(BC=1024, num_warps=4), dict(BC=4096, num_warps=8)])
    for c in cfgs:
        got = K.compile(k, "cuda", _config=c)(x=xc, w=wc).cpu()
        assert torch.equal(bits(got), want), c
    got = K.compile(k, "cuda", tune=True, deterministic=True)(x=xc, w=wc).cpu()
    assert torch.equal(bits(got), want)
    print(f"bsum n={n} sha256 {hashlib.sha256(want.numpy().tobytes()).hexdigest()}")


@cuda_only
def test_triton_binned_softmax_and_column_sum_are_config_free():
    X = torch.randn(48, 3000, device="cuda")
    outs = [K.compile(_softmax(), "cuda", order_free="binned", _config=c)(x=X)
            for c in (dict(BR=1, num_warps=4), dict(BR=4, num_warps=8), dict(BR=2, num_warps=2))]
    assert all(torch.equal(bits(outs[0]), bits(o)) for o in outs[1:])
    assert torch.allclose(outs[0], torch.softmax(X, 1), rtol=1e-5, atol=1e-7)
    G = torch.randn(5000, 33) * 1e3       # above TILE_SINGLE_MAX (4096) rows: the looped kernel, BC configs
    want = bits(O.binned_sum(G, 0))
    cs = K.compile(_colsum(), "cuda", order_free="binned")
    assert torch.equal(bits(cs(g=G.cuda()).cpu()), want)
    for c in (dict(BC=128, num_warps=2), dict(BC=1024, num_warps=4)):
        got = K.compile(_colsum(), "cuda", order_free="binned", _config=c)(g=G.cuda()).cpu()
        assert torch.equal(bits(got), want), c


@cuda_only
def test_torch_definition_on_the_gpu_gives_the_cpu_state():
    x = torch.cat([hard_rows(n=5000, seed=7), random_rows(8, rows=12, n=5000)])
    st = O.binned_state(x.cuda(), 1).cpu()
    assert torch.equal(st, O.binned_state(x, 1))
    assert torch.equal(bits(O.binned_finish(st.cuda()).cpu()), bits(O.binned_sum(x, 1)))
