"""Training step speed rules that must not move a bit (docs/COMPILER.md, The update in the weight
gradient epilogue).

A weight gradient kernel with the optimizer update in its epilogue tunes its own output tile: the
tile the product alone was tuned to (its "shape cache" entry) was 35% slower on the mlp AdamW step
(4096 x 4096 x 512 bfloat16, L40S), since that epilogue loads and stores the param and every slot.
Its bits stay the bits of its default config.
"""

from __future__ import annotations

import pytest
import torch

from truestar import kernel as K
from truestar.kernel import ir as kir
from truestar.kernel import tune


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


@pytest.fixture
def fresh_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRUESTAR_TUNE_BUDGET", "60")
    K.clear_memory_cache()
    tune.stats.reset()
    yield tmp_path / "cache"
    K.clear_memory_cache()


def _bufs(m, n, k, dt):
    x, dy = K.Buffer("x", (k, m), dt), K.Buffer("dy", (k, n), dt)
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", k)
    return x, dy, i, j, r, kir.Reduce("sum", r, x[r, i] * dy[r, j])


def _product(m, n, k, dt):
    x, dy, i, j, r, g = _bufs(m, n, k, dt)
    return K.kernel("wgrad", [K.output("g", (i, j), g, "float32")])


def _fused(m, n, k, dt):
    """The product with an SGD momentum update in its epilogue; the gradient itself is not stored."""
    x, dy, i, j, r, g = _bufs(m, n, k, dt)
    v, p = K.Buffer("v", (m, n), "float32"), K.Buffer("p", (m, n), "float32")
    v2 = g * 0.1 + v[i, j] * 0.9
    kern = K.kernel("wgrad_update", [K.output("v2", (i, j), v2, "float32"),
                                      K.output("p2", (i, j), p[i, j] - v2 * 0.01, "float32")])
    kern.wgrad_update = True      # as compiler/lower.py marks the kernels it forms
    return kern


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


@gpu
def test_gpu_fused_update_tunes_its_own_tile_not_the_products(fresh_cache):
    """Before: the fused kernel took the product's tuned config ("shape cache") without a search."""
    m = n = 1024
    k = 512
    torch.manual_seed(0)
    x = torch.randn(k, m, device="cuda").to(torch.bfloat16)
    dy = torch.randn(k, n, device="cuda").to(torch.bfloat16)
    v = torch.randn(m, n, device="cuda")
    p = torch.randn(m, n, device="cuda")
    prod = K.compile(_product(m, n, k, "bfloat16"), "cuda", tune=True)
    g = prod(x=x, dy=dy)
    torch.cuda.synchronize()
    assert tune.stats.searches == 1
    fused = K.compile(_fused(m, n, k, "bfloat16"), "cuda", tune=True)
    out = fused(x=x, dy=dy, v=v, p=p)
    (_, _, src), = fused.launch_configs()
    assert src != "shape cache", src
    assert tune.stats.searches == 2
    # whatever tile it tuned to, the bits are those of its default config and of the separate kernels
    plain = K.compile(_fused(m, n, k, "bfloat16"), "cuda", tune=False)
    ref = plain(x=x, dy=dy, v=v, p=p)
    (_, _, psrc), = plain.launch_configs() or [(None, None, "default")]
    assert psrc != "shape cache"
    for name in ("v2", "p2"):
        assert _bits(out[name]) == _bits(ref[name]), name
    g64 = x.double().T @ dy.double()
    v64 = g64 * 0.1 + v.double() * 0.9
    assert torch.allclose(out["v2"].double(), v64, rtol=1e-5, atol=1e-5)
    assert torch.allclose(out["p2"].double(), p.double() - v64 * 0.01, rtol=1e-5, atol=1e-5)
    del g


# ----------------------------------------------------------------------------- linear cross entropy

def test_linear_cross_entropy_dx_tile_follows_its_output_tiles():
    """A 16 bit dx with at least DX_WIDE_TILES tiles of 64 x 128 takes that tile (the Llama head's
    2040 x 512 dx was 0.078 ms with 32 x 64 tiles, 0.046 ms with 64 x 128); fewer tiles keep the
    table's. Before: one tile per dtype and product (gemm_config took no sizes)."""
    from truestar.compiler import fused_ce as F
    small = F.GEMM_TILES[("low", "dx")]
    assert F.gemm_config(torch.bfloat16, "dx", 2040, 512) == F.DX_WIDE
    assert F.gemm_config(torch.float16, "dx", 512, 4096) == F.DX_WIDE
    assert F.gemm_config(torch.bfloat16, "dx", 512, 1024) == small          # 64 tiles
    assert F.gemm_config(torch.bfloat16, "dx", 32, 512) == small
    assert F.gemm_config(torch.float32, "dx", 2040, 512) == F.GEMM_TILES[("f32", "dx")]
    assert F.gemm_config(torch.bfloat16, "logits", 2040, 4096) == F.GEMM_TILES[("low", "logits")]
    # the K walk is the table's: only the output tile moves
    assert F.DX_WIDE[2] == small[2]


@gpu
def test_gpu_linear_cross_entropy_wide_dx_tile_keeps_the_bits(monkeypatch):
    from truestar.compiler import fused_ce as F
    torch.manual_seed(0)
    x = torch.randn(2040, 512, device="cuda").bfloat16()
    w = (torch.randn(4096, 512, device="cuda") / 512 ** 0.5).bfloat16()
    t = torch.randint(0, 4096, (2040,), device="cuda")

    def run():
        return F.linear_cross_entropy(x, w, None, t, "mean", -100, grads=True, out_dtype=torch.float32)
    assert F.gemm_config(torch.bfloat16, "dx", 2040, 512) == F.DX_WIDE
    wide = [o.clone() for o in run()]
    monkeypatch.setattr(F, "DX_WIDE_TILES", 10 ** 9)
    narrow = run()
    for a, b in zip(wide, narrow):
        assert _bits(a) == _bits(b)


def test_linear_cross_entropy_tuned_tiles_keep_the_k_walk():
    """The head's products search only tiles with the table's BK (the K walk, so the order of every
    sum), the table's config first. Before: the table's config was the only one."""
    from truestar.compiler import fused_ce as F
    for role in ("logits", "dx", "dw"):
        base = F.gemm_config(torch.bfloat16, role, 2040, 4096 if role == "logits" else 512)
        cands = F.tune_candidates(base)
        assert cands[0] == tuple(base) and len(cands) == len(set(cands)) > 4
        assert all(c[2] == base[2] for c in cands)


@gpu
def test_gpu_linear_cross_entropy_tuned_tiles_keep_the_bits(monkeypatch):
    """A product of at least TUNE_WORK multiply adds runs the searched tile (here the search is
    made to pick the last candidate of each product), and the loss, dx and dw are the bits of the
    table's tiles (TRUESTAR_TUNE=off). A call made while a CUDA graph records never searches.
    Before: every product ran the table's tile."""
    from truestar.compiler import fused_ce as F
    from truestar.kernel import tune as T
    torch.manual_seed(0)
    x = torch.randn(2040, 512, device="cuda").bfloat16()
    w = (torch.randn(4096, 512, device="cuda") / 512 ** 0.5).bfloat16()
    t = torch.randint(0, 4096, (2040,), device="cuda")

    def run():
        return F.linear_cross_entropy(x, w, None, t, "mean", -100, grads=True, out_dtype=torch.bfloat16)
    monkeypatch.setenv("TRUESTAR_TUNE", "off")
    F._TUNED.clear()
    table = [o.clone() for o in run()]
    assert not F._TUNED
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")      # search here, not a cached record
    picked = []

    def last(make, cands, budget=None):
        picked.append(cands[-1]["tile"])
        return cands[-1], {}
    monkeypatch.setattr(T, "search", last)
    tuned = run()
    assert len(picked) == 3
    assert sorted(F._TUNED.values()) == sorted(tuple(p) for p in picked)
    for a, b in zip(table, tuned):
        assert _bits(a) == _bits(b)
    # recording a graph: no search, the table's tile for a product not seen before
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()          # the launches warmed up on a side stream
    torch.cuda.current_stream().wait_stream(s)
    F._TUNED.clear()
    picked.clear()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    assert not picked and not F._TUNED


# --------------------------------------------------------------------------- the last donated input


class _Twice(torch.nn.Module):
    def forward(self, a, b):
        return a * 2.0, b * 3.0


@gpu
def test_gpu_the_last_donated_input_is_written_in_place_too():
    """Plan._run's loop variable held the last input while the steps ran: one reference more than
    the runtime's slot, so memory.sole_owner refused to write over it and that output got a new
    buffer. A training step's last carried value (a Llama head's second moment, 8 MB) was then
    copied back on every graph replay."""
    from truestar import ir
    from truestar.compiler import compile_program
    prog = ir.import_module(_Twice(), (torch.randn(64, 32), torch.randn(64, 32)))
    for dev in ["cuda"]:
        cp = compile_program(prog, dev, "float32", verify="off", graphs="off")
        for _ in range(3):
            a, b = torch.randn(64, 32, device=dev), torch.randn(64, 32, device=dev)
            want = (a * 2.0, b * 3.0)
            pa, pb = a.data_ptr(), b.data_ptr()
            ins = [a, b]
            del a, b
            outs = cp(ins, donate=True)
            assert torch.equal(outs[0], want[0]) and torch.equal(outs[1], want[1])
            assert outs[0].data_ptr() == pa, dev
            assert outs[1].data_ptr() == pb, f"{dev}: the last donated input was not written in place"


@gpu
def test_gpu_a_captured_adamw_step_copies_back_no_carried_tensor():
    """Every carried tensor of a graphed AdamW step is written in place; only the step count may be
    copied back (a scalar the plan makes anew)."""
    import copy
    from torch import nn
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10)).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
    step = T.build_train_step(prog, T.CrossEntropy(), T.AdamW(1e-3, weight_decay=0.01), params=model)
    plain = CompiledTrainStep(step, "cuda", "float32")
    graph = CompiledTrainStep(step, "cuda", "float32", graph=True, warmup=2)
    g = torch.Generator().manual_seed(1)
    for k in range(5):
        x, y = torch.randn(16, 32, generator=g).cuda(), torch.randint(0, 10, (16,), generator=g).cuda()
        a, b = plain(x, y, lr=1e-3), graph(x, y, lr=1e-3)
        assert all(torch.equal(p, q) for p, q in zip(a, b)), k
    assert graph._g is not None and set(graph.copied_back) <= {"step"}, graph.copied_back
    for n, t in plain.carried_state().items():
        assert torch.equal(t, graph.carried_state()[n]), n


# --------------------------------------------------------------------------- a batch bound by address


def _graph_pair():
    import copy
    from torch import nn
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10)).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=256)},))
    step = T.build_train_step(prog, T.CrossEntropy(), T.SGD(1e-2, momentum=0.9), params=model)
    return CompiledTrainStep(step, "cuda", "float32"), CompiledTrainStep(step, "cuda", "float32", graph=True, warmup=2)


def _copies(fn):
    """Names of the copies (memcpys and copy kernels) one call of fn launches."""
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in p.events() if e.device_type.name == "CUDA"
            and ("Memcpy" in e.name or "copy" in e.name.lower())]


@gpu
def test_gpu_a_batch_passed_as_the_same_memory_is_not_copied_per_replay():
    """The graphed step reads a batch the caller keeps passing as the same tensors where it is: a
    replay launches no copy of it (the only device to device copies left are the documented copy
    backs, ``copied_back``: the step count, a scalar the plan makes anew), reads what the caller
    wrote into those tensors since, and gives the plain call's bits; other tensors for that input
    record the step again with copies (one per batch input, counted the same way) and never write
    the caller's tensors.

    The count was [] before 2026-12-09 and passed only where the profiler missed the replay's
    memcpy nodes: in a process's first profiler session a graph instantiated before it shows its
    kernels and its device to host copy but no device to device copy (measured on an L40S, torch
    2.15.0: the same replay read [cast, DtoH] first and [DtoD, cast, DtoH, DtoD] in any later
    session), and at 0dbf2d33 a CPU only session earlier in the worker left every later session
    without CUDA events (6f6ccb40). The replay always held two: the 0 dim step count copied back,
    and torch.stack of the one index check flag (now read where it is, compiler/runtime.py
    raise_pending). The profiler is started once before the graph is made, so the count sees them."""
    _copies(lambda: torch.zeros(4, device="cuda").clone())
    plain, graph = _graph_pair()
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(128, 32, generator=g).cuda(), torch.randint(0, 10, (128,), generator=g).cuda()
    for k in range(4):
        a, b = plain(x, y, lr=1e-2), graph(x, y, lr=1e-2)
        assert all(torch.equal(p, q) for p, q in zip(a, b)), k
    got = _copies(lambda: graph(x, y, lr=1e-2))          # (casts inside the graph are kernels)
    assert graph._g is not None and set(graph.copied_back) <= {"step"}, graph.copied_back
    assert len([q for q in got if "Device -> Device" in q]) == len(graph.copied_back), got
    assert sorted(graph.bound_batch) == sorted(graph.step_def.batch_inputs)
    plain(x, y, lr=1e-2)
    for k in range(3):                       # the loader fills the same buffers in place
        x.copy_(torch.randn(128, 32, generator=g))
        y.copy_(torch.randint(0, 10, (128,), generator=g))
        a, b = plain(x, y, lr=1e-2), graph(x, y, lr=1e-2)
        assert all(torch.equal(p, q) for p, q in zip(a, b)), k
    keep = x.clone()
    for k in range(3):                       # fresh tensors: recorded again, with copies
        x2 = torch.randn(128, 32, generator=g).cuda()
        y2 = torch.randint(0, 10, (128,), generator=g).cuda()
        a, b = plain(x2, y2, lr=1e-2), graph(x2, y2, lr=1e-2)
        assert all(torch.equal(p, q) for p, q in zip(a, b)), k
    assert graph.recaptures == 1 and graph.bound_batch == [] and torch.equal(x, keep)
    for n, t in plain.carried_state().items():
        assert torch.equal(t, graph.carried_state()[n]), n
    got = _copies(lambda: graph(x2, y2, lr=1e-2))        # the copying recording: one copy per batch input
    want = len(graph.copied_back) + len(graph.step_def.batch_inputs)
    assert len([q for q in got if "Device -> Device" in q]) == want, got
