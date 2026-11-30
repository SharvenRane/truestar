"""Cost of float64 verification (docs/VERIFY_COST.md): the CPU reference frees dead values, the error
model memo is capped, the chunked partial sums are batched, and none of it changes a verdict."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from truestar import ir, tolerance as TL, train as T
from truestar.ir import reference as iref


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 8, 3, padding=1)
        self.fc = nn.Linear(8 * 8 * 8, 10)

    def forward(self, x):
        return self.fc(F.relu(self.c(x)).flatten(1))


def _step(opt=None):
    torch.manual_seed(0)
    m = Net().eval()
    x = torch.randn(4, 3, 8, 8)
    y = torch.randint(0, 10, (4,))
    prog = ir.import_module(m, (x,), name="vc")
    st = T.build_train_step(prog, T.CrossEntropy(), opt or T.AdamW(1e-3), params=m)
    ins = []
    for i, n in enumerate(v.name for v in st.program.inputs):
        ins.append(x if i == 0 else y if i == 1 else torch.tensor(1e-3) if n == "lr" else st.initial[n].float())
    return st.program, ins


def test_the_cpu_reference_frees_dead_values_with_the_same_bits():
    prog, ins = _step()
    outs = iref.run(prog, *ins)
    every, named = iref.run(prog, *ins, return_all=True)
    assert len(named) > len(outs)
    for a, b in zip(outs, every):
        assert torch.equal(a, b)


def _loop_sigma(x, y, u):
    s = acc = lin = smax = None
    for k0 in range(0, x.shape[-1], TL.CHUNK):
        xb, yb = x[..., k0:k0 + TL.CHUNK], y[..., k0:k0 + TL.CHUNK, :]
        p, a = xb @ yb, xb.abs() @ yb.abs()
        s = p if s is None else s + p
        m = s.abs() + a
        acc = m.pow(2) * xb.shape[-1] if acc is None else acc + m.pow(2) * xb.shape[-1]
        lin = m * xb.shape[-1] if lin is None else lin + m * xb.shape[-1]
        smax = s.abs() if smax is None else torch.maximum(smax, s.abs())
    ok = TL._independent((x != 0).to(x.dtype) @ (y != 0).to(y.dtype), s, (x * x) @ (y * y), smax, u)
    return torch.where(ok, u * torch.sqrt(acc), u * lin)


@pytest.mark.parametrize("xs,ys", [((40, 1000), (1000, 9)), ((2, 1, 6, 70), (4, 70, 5)), ((8, 33), (33, 1))])
@pytest.mark.parametrize("block", [1 << 24, 50])
def test_batched_partial_sums_match_the_chunk_loop(xs, ys, block, monkeypatch):
    monkeypatch.setattr(TL, "SIGMA_BLOCK_ELEMENTS", block)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(xs, dtype=torch.float64, generator=g)
    y = torch.randn(ys, dtype=torch.float64, generator=g)
    for xx in (x, torch.ones_like(x)):           # random terms, and a constant (the linear tier)
        a, b = TL._partial_sum_sigma(xx, y, 2.0 ** -24), _loop_sigma(xx, y, 2.0 ** -24)
        assert a.shape == b.shape
        assert float(((a - b).abs() / b.abs()).max()) < 1e-14


def test_a_capped_memo_recomputes_and_keeps_the_verdict(monkeypatch):
    prog, ins = _step()
    fl = [k for k, v in enumerate(prog.outputs) if v.type.dtype.is_floating_point]

    def fn(*xs):
        r = iref.run(prog, *xs)
        return tuple(r[k] for k in fl)
    got = tuple(o.float() for o in fn(*ins))
    full = TL.derive(fn, tuple(ins), like=got, dtype=torch.float32, cache=False)
    monkeypatch.setenv("TRUESTAR_VERIFY_MEMO_MB", "0")
    seen = []
    keep = TL._memo_keep

    def spy(memo, func, val):
        r = keep(memo, func, val)
        # sums' and norms' clean pass sigmas are kept past any budget (their tier tests)
        if isinstance(val, torch.Tensor) and str(func.overloadpacket) not in TL._CLEAN_SIGMA:
            seen.append(r is TL._RECOMPUTE)
        return r
    monkeypatch.setattr(TL, "_memo_keep", spy)
    capped = TL.derive(fn, tuple(ins), like=got, dtype=torch.float32, cache=False)
    assert any(seen) and all(seen)
    for a, b in zip(full.sigma, capped.sigma):
        if a.numel():
            assert torch.allclose(a, b, rtol=1e-3, atol=0)   # recomputed from each run's own inputs
    ra, rb = full.check(got, explain=False), capped.check(got, explain=False)
    assert [o.ok for o in ra.outputs] == [o.ok for o in rb.outputs]
    assert all(o.ok for o in ra.outputs)


def test_elementwise_sigmas_are_not_kept():
    memo = TL._Memo(1 << 30)
    t = torch.ones(4, dtype=torch.float64)
    assert TL._memo_keep(memo, torch.ops.aten.mul.Tensor, t) is TL._RECOMPUTE
    assert TL._memo_keep(memo, torch.ops.aten.mm.default, t) is t
    assert memo.used == 32
    small = TL._Memo(16)
    assert TL._memo_keep(small, torch.ops.aten.mm.default, t) is TL._RECOMPUTE
    none = TL._Memo(0)
    assert TL._memo_keep(none, torch.ops.aten.sum.dim_IntList, t) is t   # clean pass sigma
    assert none.used == 0 and none.clean_used == 32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_reference_contractions_take_the_crt_matmul(monkeypatch):
    from truestar.kernel import reference as kref
    monkeypatch.setenv("TRUESTAR_VERIFY_F64", "crt")
    monkeypatch.setattr(kref, "SLICED_MIN_WORK", 1)
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(64, 96, dtype=torch.float64, device="cuda", generator=g)
    w = torch.randn(32, 96, dtype=torch.float64, device="cuda", generator=g)
    before = kref.sliced_stats["used"]
    y = iref.IMPLS["linear"]({}, [a, w, None], (64, 32))
    assert kref.sliced_stats["used"] == before + 1
    exact = (a.cpu().to(torch.float64) @ w.cpu().t())
    assert float((y.cpu() - exact).abs().max()) <= 1e-12 * float((a.abs() @ w.abs().t()).max())


@pytest.mark.parametrize("code,warns", [("TS1435", True), ("TS1430", False)])
def test_einsum64_warns_and_counts_a_crt_mismatch(code, warns, monkeypatch):
    """A CRT result that disagrees with its CPU check (TS1435) is a wrong result, not a refusal:
    einsum64 falls back to the native float64 einsum, but warns and counts it (r2 review). A
    refusal (TS1430, device unsupported) falls back quietly, as before."""
    import warnings
    from truestar.kernel import ozaki2
    from truestar.kernel import reference as kref
    monkeypatch.setenv("TRUESTAR_VERIFY_F64", "crt")
    monkeypatch.setattr(kref, "SLICED_MIN_WORK", 1)
    monkeypatch.setattr(kref, "_on_cuda", lambda a, b: True, raising=False)

    def bad(spec, x, y):
        raise ozaki2.Ozaki2Error(code, "injected")
    monkeypatch.setattr(ozaki2, "crt_einsum", bad)
    g = torch.Generator().manual_seed(0)
    a = torch.randn(8, 16, dtype=torch.float64, generator=g)
    b = torch.randn(16, 4, dtype=torch.float64, generator=g)
    before = dict(kref.sliced_stats)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = kref.einsum64("ik,kj->ij", a, b)
    assert torch.equal(r, torch.einsum("ik,kj->ij", a, b))
    hit = [x for x in w if "TS1435" in str(x.message)]
    assert bool(hit) == warns
    assert kref.sliced_stats.get("crt_mismatch", 0) - before.get("crt_mismatch", 0) == int(warns)


def _peak_live_bytes(prog, ins, monkeypatch, return_all):
    """The most bytes of node results alive at once during iref.run (weak references only)."""
    import weakref
    live = []
    peak = [0]

    def wrap(fn):
        def run(attrs, args, shape, **kw):
            out = fn(attrs, args, shape, **kw)
            for t in (out if isinstance(out, (list, tuple)) else [out]):
                if isinstance(t, torch.Tensor):
                    live.append((weakref.ref(t), t.numel() * t.element_size()))
            now = sum(n for r, n in live if r() is not None)
            peak[0] = max(peak[0], now)
            return out
        return run
    for op, fn in list(iref.IMPLS.items()):
        monkeypatch.setitem(iref.IMPLS, op, wrap(fn))
    res = iref.run(prog, *ins, return_all=return_all)
    del res
    return peak[0], max(n for _, n in live)


def test_the_cpu_reference_peak_memory_stays_a_few_values():
    """35e2eba: the CPU reference frees a value after its last reader, so a deep chain holds a
    few intermediates at a time, not all of them (return_all keeps all, as asked)."""
    torch.manual_seed(0)
    layers = []
    for _ in range(12):
        layers += [nn.Linear(256, 256), nn.ReLU()]
    m = nn.Sequential(*layers).eval()
    x = torch.randn(64, 256)
    prog = ir.import_module(m, (x,), name="chain")
    with monkeypatch_ctx() as mp:
        freed, one = _peak_live_bytes(prog, [x], mp, False)
    with monkeypatch_ctx() as mp:
        kept, _ = _peak_live_bytes(prog, [x], mp, True)
    assert freed <= 4 * one, (freed, one)       # at most a few [64, 256] float64 values
    assert kept >= 20 * one, (kept, one)        # every one of the 24 node results


def monkeypatch_ctx():
    return pytest.MonkeyPatch.context()


def _fusion_plan(prog, no_memo):
    """The kernels the fusion pass picks for prog on the CPU lowering (no kernel is compiled):
    root, inputs and IR nodes of each, and how many verdicts were computed."""
    from truestar.compiler import lower as L
    from truestar.compiler.coverage_rules import lower_composites
    from truestar.compiler.runtime import Plan, _Builder
    prog = lower_composites(prog)
    opts, table = L.Options("cpu"), L.DimTable([])
    built = [0]
    with pytest.MonkeyPatch.context() as mp:
        orig = L.Lowering._reject

        def counted(self, root, mat, pick=True):
            built[0] += 1
            return orig(self, root, mat, pick)
        mp.setattr(L.Lowering, "_reject", counted)
        if no_memo:
            mp.setattr(L.Lowering, "reject",
                       lambda self, root, mat, pick=True: self._reject(root, mat, pick))
        lw = L.Lowering(prog, opts, table, "memo")
        lw.lower_nodes(_Builder(Plan(prog, "memo", opts, table), lw))
        specs = lw.fuse()
    plan = [(s.root.name, tuple(v.name for v in s.inputs), tuple(id(n) for n in s.nodes), s.plan_kind)
            for s in specs]
    mat = sorted(lv.name for lv in lw.lvs if getattr(lv, "force_mat", False))
    return plan, mat, built[0]


def test_fusion_decisions_are_the_same_with_and_without_the_verdict_memo():
    """be02314: fusion keeps each kernel verdict per (root, inlined values). With the memo off
    (every verdict recomputed) the pass picks the same kernels over the same nodes and inputs,
    and the memo computes fewer verdicts."""
    prog, _ = _step()
    with_memo, mat1, built1 = _fusion_plan(prog, False)
    without, mat0, built0 = _fusion_plan(prog, True)
    assert len(with_memo) > 5
    assert with_memo == without and mat1 == mat0
    assert built1 < built0, (built1, built0)
