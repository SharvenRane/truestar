"""TRUESTAR_L2_PERSIST (compiler/l2persist.py): a persisting L2 window over a graphed program's
constants. A cache hint only: the outputs keep their bits, the device's persisting L2 limit is the
window's only while a replay runs, and the limit the process had before is back after every call."""

import os
import tempfile

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar.compiler import l2persist as L  # noqa: E402


def test_densest_span_picks_the_most_covered_window():
    spans = [(1000, 100), (1100, 100), (5000, 4000), (9000, 10), (20000, 50)]
    assert L.densest_span(spans, 300) == (5000, 300, 300)               # the big span wins
    assert L.densest_span([s for s in spans if s[1] < 1000], 300) == (1000, 200, 200)
    assert L.densest_span(spans, 4010) == (5000, 4010, 4010)
    assert L.densest_span(spans, 2500) == (5000, 2500, 2500)          # clipped to the width
    assert L.densest_span([(10, 100), (10, 100), (50, 100)], 1000) == (10, 140, 140)   # overlaps once
    assert L.densest_span([], 100) == (0, 0, 0)
    # with a persisting budget two far apart constants do not stretch the window over the gap
    assert L.densest_span([(0, 100), (10000, 100)], 10 ** 6) == (0, 10100, 200)
    assert L.densest_span([(0, 100), (10000, 100)], 10 ** 6, budget=1000) == (0, 100, 100)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("TRUESTAR_L2_PERSIST", raising=False)
    assert not L.enabled()
    monkeypatch.setenv("TRUESTAR_L2_PERSIST", "1")
    assert L.enabled()


@pytest.mark.parametrize("pkg", ["cuda_runtime", "cu13"])
def test_the_runtime_is_found_in_the_cuda_wheels(monkeypatch, tmp_path, pkg):
    """CUDA 12 wheels keep cudart in nvidia/cuda_runtime/lib, the CUDA 13 wheels in nvidia/cu13/lib
    (libcudart.so.13); a fake nvidia package over a temporary directory stands in for either."""
    import sys
    import types
    lib = tmp_path / "nvidia" / pkg / "lib"
    lib.mkdir(parents=True)
    name = "libcudart.so.13" if pkg == "cu13" else "libcudart.so.12"
    (lib / name).write_bytes(b"")
    fake = types.ModuleType("nvidia")
    fake.__path__ = [str(tmp_path / "nvidia")]
    monkeypatch.setitem(sys.modules, "nvidia", fake)
    for sub in ("nvidia.cuda_runtime", "nvidia.cu13"):   # undo takes out the fakes imported below
        monkeypatch.setitem(sys.modules, sub, None)
        monkeypatch.delitem(sys.modules, sub)
    tried = []

    def cdll(path):
        tried.append(path)
        if path != str(lib / name):
            raise OSError("not the fake")
        return "fake cudart"
    monkeypatch.setattr(L.ctypes, "CDLL", cdll)
    monkeypatch.setattr(L, "_rt", None)
    monkeypatch.setattr(L, "status", "not loaded")
    assert L.runtime() == "fake cudart", (L.status, tried)
    assert L.status == f"loaded {name}"


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(256, 512), nn.Linear(512, 512), nn.Linear(512, 100)

    def forward(self, x):
        return self.l3(torch.relu(self.l2(torch.relu(self.l1(x)))))


def _graphed():
    from truestar import ir
    from truestar import kernel as K
    from truestar.compiler import compile_program
    torch.manual_seed(0)
    m = _Mlp().eval()
    x = torch.randn(2, 256)
    K.clear_memory_cache()
    cp = compile_program(ir.import_module(m, (x,), name="l2mlp"), "cuda", "float32")
    return cp.graphed(), x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_window_keeps_the_bits_and_restores_the_limit(monkeypatch):
    rt = L.runtime()
    assert rt is not None, L.status
    if L._attr(rt, L.ATTR_MAX_PERSISTING, torch.cuda.current_device()) <= 0:
        pytest.skip("this GPU has no persisting L2")
    xs = [torch.randn(2, 256, device="cuda", generator=torch.Generator("cuda").manual_seed(s)) for s in range(4)]

    monkeypatch.delenv("TRUESTAR_L2_PERSIST", raising=False)
    g0, _ = _graphed()
    want = [g0([x])[0].clone() for x in xs] + [g0([x])[0].clone() for x in xs]
    assert g0._l2 is None

    prev = L.get_limit(rt)
    seen = []
    enter = L._Around.__enter__

    def spy(self):
        out = enter(self)
        seen.append(L.get_limit(rt))         # the limit while the replay runs
        return out
    monkeypatch.setattr(L._Around, "__enter__", spy)
    monkeypatch.setenv("TRUESTAR_L2_PERSIST", "1")
    g1, _ = _graphed()
    got = []
    for x in xs + xs:
        got.append(g1([x])[0].clone())
        assert L.get_limit(rt) == prev, "the previous persisting L2 limit is back after the call"
    assert g1._l2 is not None and g1._l2.num_bytes > 0 and 0 < g1._l2.hit_ratio <= 1
    consts = sum(t.numel() * t.element_size() for t in g1.cp.plan.template
                 if isinstance(t, torch.Tensor) and t.is_cuda)
    # the window sits on constants: it covers some, starts and ends on one, and fits the device limit
    assert 0 < g1._l2.covered <= consts and g1._l2.covered <= g1._l2.num_bytes
    assert g1._l2.num_bytes <= L._attr(rt, L.ATTR_MAX_WINDOW, torch.cuda.current_device())
    starts = {t.data_ptr() for t in g1.cp.plan.template if isinstance(t, torch.Tensor) and t.is_cuda}
    assert g1._l2.base in starts
    # the limit while a replay runs is the window's set aside (the driver rounds it up to its granularity)
    assert seen and all(v >= g1._l2.persist_bytes for v in seen), (seen, g1._l2.persist_bytes)
    assert g1.replays >= len(xs)                       # replays ran under the window
    for a, b in zip(want, got):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_limit_set_by_the_caller_is_kept(monkeypatch):
    rt = L.runtime()
    if rt is None or L._attr(rt, L.ATTR_MAX_PERSISTING, torch.cuda.current_device()) <= 0:
        pytest.skip("no persisting L2")
    old = L.get_limit(rt)
    mine = min(1 << 20, L._attr(rt, L.ATTR_MAX_PERSISTING, torch.cuda.current_device()))
    assert rt.cudaDeviceSetLimit(L.LIMIT_PERSISTING_L2, L.ctypes.c_size_t(mine)) == 0
    try:
        mine = L.get_limit(rt)              # the driver may round it
        monkeypatch.setenv("TRUESTAR_L2_PERSIST", "1")
        g, _ = _graphed()
        x = torch.randn(2, 256, device="cuda")
        for _ in range(3):
            g([x])
            assert L.get_limit(rt) == mine
    finally:
        rt.cudaDeviceSetLimit(L.LIMIT_PERSISTING_L2, L.ctypes.c_size_t(old))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_scoped_block_keeps_the_set_aside_and_restores_it_on_exit(monkeypatch):
    """with truestar.l2_persist(g): the limit is the window's for the whole block (no per call set
    and restore), graphs recorded inside carry the window, bits equal the plain graph, the previous
    limit is back after the block; nested blocks leave the limit to the outermost."""
    import truestar
    rt = L.runtime()
    if rt is None or L._attr(rt, L.ATTR_MAX_PERSISTING, torch.cuda.current_device()) <= 0:
        pytest.skip("no persisting L2")
    monkeypatch.delenv("TRUESTAR_L2_PERSIST", raising=False)
    xs = [torch.randn(2, 256, device="cuda", generator=torch.Generator("cuda").manual_seed(s)) for s in range(3)]
    g0, _ = _graphed()
    want = [g0([x])[0].clone() for x in xs]
    prev = L.get_limit(rt)
    calls = []
    monkeypatch.setattr(L._Around, "__enter__", lambda self: calls.append(1) or self)
    g1, _ = _graphed()
    with truestar.l2_persist(g1) as s:
        assert L.scoped() and s.window is not None
        inside = L.get_limit(rt)
        assert inside >= s.window.persist_bytes
        got = []
        for x in xs + xs:
            got.append(g1([x])[0].clone())
            assert L.get_limit(rt) == inside                # held across calls
        with truestar.l2_persist(g1):
            g1([xs[0]])
        assert L.get_limit(rt) == inside                    # the inner block left it alone
        assert g1._l2_scope_caps and g1._l2 is None          # recorded on the window's stream, no per call mode
    assert not L.scoped() and L.get_limit(rt) == prev
    assert calls == []                                       # no per call set and restore inside a block
    for a, b in zip(want + want, got):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_scoped_block_restores_the_limit_when_it_raises(monkeypatch):
    import truestar
    rt = L.runtime()
    if rt is None or L._attr(rt, L.ATTR_MAX_PERSISTING, torch.cuda.current_device()) <= 0:
        pytest.skip("no persisting L2")
    monkeypatch.delenv("TRUESTAR_L2_PERSIST", raising=False)
    g, _ = _graphed()
    prev = L.get_limit(rt)
    with pytest.raises(RuntimeError, match="planted"):
        with truestar.l2_persist(g):
            g([torch.randn(2, 256, device="cuda")])
            assert L.get_limit(rt) != prev or prev > 0
            raise RuntimeError("planted")
    assert not L.scoped() and L.get_limit(rt) == prev and g._l2_scope == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_graph_recorded_before_the_block_is_reported_once(monkeypatch):
    """The limitation is not silent: replaying inside the block a graph recorded before it warns
    TS803 once per graph; a graph recorded inside the block does not; the bits are the same."""
    import warnings
    import truestar
    rt = L.runtime()
    if rt is None or L._attr(rt, L.ATTR_MAX_PERSISTING, torch.cuda.current_device()) <= 0:
        pytest.skip("no persisting L2")
    monkeypatch.delenv("TRUESTAR_L2_PERSIST", raising=False)
    g, _ = _graphed()
    x = torch.randn(2, 256, device="cuda")
    y0 = g([x])[0].clone()                                  # recorded outside any block
    g2, _ = _graphed()                                      # first called inside its block
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with truestar.l2_persist(g):
            ys = [g([x])[0].clone() for _ in range(3)]      # the old graph: one warning
        with truestar.l2_persist(g2):
            ys += [g2([x])[0].clone() for _ in range(3)]    # recorded inside: none
    ts803 = [w for w in seen if "TS803" in str(w.message)]
    assert len(ts803) == 1, [str(w.message) for w in seen]
    assert all(torch.equal(y.view(torch.int32), y0.view(torch.int32)) for y in ys)
    from truestar.codes import CODES
    assert "TS803" in CODES
