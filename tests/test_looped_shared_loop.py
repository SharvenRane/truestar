"""The reductions of a looped tile kernel (kern_loop) share one chunk loop (triton_backend.looped_groups):
the same bits as a loop per reduction, and each input row read once for all of them.

A batch norm backward in eval form sums g * xhat and g over each channel's H * W (the stem of
resnet18: 2048 rows of 12544). With a loop per sum its looped kernel read g twice from memory for
the two sums. Each sum still takes tl.sum of the same (1, BC) block of each chunk, at the same BC and
warps, and adds it to its own accumulator in chunk order, so the same values are added in the same
order (reports-fixall/C_r4_bn.md)."""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler as kcompiler  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


def _outs(out):
    """A compiled kernel's outputs as a list (a dict by output name for several outputs)."""
    if isinstance(out, dict):
        return [out[k] for k in sorted(out)]
    return list(out) if isinstance(out, (tuple, list)) else [out]


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    return t.reshape(-1).numpy().tobytes()


def _bn_backward(N, C, L, gdt, xdt, odt):
    """An eval batch norm backward over (N, C, L): per (n, c) row sum(g * (x - m) / sqrt(v + eps)) and
    sum(g), and dx = g * w / sqrt(v + eps) over the row (as the resnet18 step's kernels)."""
    n, c, l = K.axis("n", N), K.axis("c", C), K.axis("l", L)
    g, x = K.buffer("g", (N, C, L), gdt), K.buffer("x", (N, C, L), xdt)
    m, v, w = (K.buffer(s, (C,), "float32") for s in ("m", "v", "w"))
    gl, xl = kir.Load(g, (n, c, l)), kir.Load(x, (n, c, l))
    rs = kir.sqrt(kir.Load(v, (c,)) + 1e-5)
    s1 = kir.Reduce("sum", l, gl * ((xl - kir.Load(m, (c,))) / rs))
    s2 = kir.Reduce("sum", l, gl)
    dx = gl * kir.Load(w, (c,)) / rs
    return K.kernel("bnbwd", [K.output("dx", (n, c, l), dx, odt), K.output("s1", (n, c), s1, "float32"),
                              K.output("s2", (n, c), s2, "float32")])


def _stats(R, L, dt):
    """Three reductions of two inputs in one row expression: sum(a * b) + max(a) - min(b) / L."""
    r, l = K.axis("r", R), K.axis("l", L)
    a, b = K.buffer("a", (R, L), dt), K.buffer("b", (R, L), dt)
    al, bl = kir.Load(a, (r, l)), kir.Load(b, (r, l))
    e = kir.Reduce("sum", l, al * bl) + kir.Reduce("max", l, al) - kir.Reduce("min", l, bl) / float(L)
    return K.kernel("stats", [K.output("y", (r,), e, dt)])


def _softmax(R, L, dt):
    """A sum that reads a max: two loops (the sum's terms need the finished max)."""
    r, l = K.axis("r", R), K.axis("l", L)
    a = K.buffer("a", (R, L), dt)
    al = kir.Load(a, (r, l))
    mx = kir.Reduce("max", l, al)
    s = kir.Reduce("sum", l, kir.exp(al - mx))
    return K.kernel("smax", [K.output("y", (r, l), kir.exp(al - mx) / s, dt)])


def _single(R, L, dt):
    r, l = K.axis("r", R), K.axis("l", L)
    a = K.buffer("a", (R, L), dt)
    return K.kernel("rsum", [K.output("y", (r,), kir.Reduce("sum", l, kir.Load(a, (r, l))), dt)])


def _loop_src(k):
    ck = kir.canonicalize(k)[0]
    p = tb.plan(ck)
    assert tb.config_kind(p, {}) == "tile_looped", k.name
    src, _ = tb.generate(ck, {})
    return src.split("def kern_loop")[1]


def _reduction_loops(loop: str) -> int:
    """Chunk loops before the first store (the reductions' loops, and a loop over the row of
    outputs that need every reduction, whose store comes inside it)."""
    return loop.split("tl.store")[0].count("for off")


def test_the_sums_of_a_looped_kernel_share_one_chunk_loop():
    loop = _loop_src(_bn_backward(4, 64, 12544, "float32", "bfloat16", "bfloat16"))
    assert _reduction_loops(loop) == 1, loop        # two sums, one loop (was 2)
    assert loop.count("for off") == 2               # then dx over the row, as before
    loop = _loop_src(_stats(37, 5000, "float32"))
    assert _reduction_loops(loop) == 1              # sum, max and min (was 3)
    # a sum of terms that read a max runs after the max's loop; then the outputs over the row
    loop = _loop_src(_softmax(8, 9000, "float32"))
    assert _reduction_loops(loop) == 3


def test_looped_groups_breaks_at_a_reduction_that_reads_another():
    l = K.axis("l", 9000)
    a = K.buffer("a", (9000,), "float32")
    x = kir.Load(a, (l,))
    mx = kir.Reduce("max", l, x)
    s = kir.Reduce("sum", l, x - mx)
    t = kir.Reduce("sum", l, x * x)
    o = kir.Reduce("osum", l, x)
    u = kir.Reduce("sum", l, x + 1.0)
    groups = tb.looped_groups([mx, s, t, o, u])
    assert [[id(r) for r in g] for g in groups] == [[id(mx)], [id(s), id(t)], [id(u)]]


def test_only_kernels_that_share_a_loop_take_a_new_cache_key():
    def key(k):
        return kcompiler._key_text(kir.canonicalize(k)[0], "triton", {})
    assert "shared_loop=v" in key(_bn_backward(2, 8, 5000, "float32", "float32", "float32"))
    assert "shared_loop=v" in key(_stats(4, 5000, "float32"))
    assert "shared_loop=v" not in key(_softmax(4, 5000, "float32"))
    assert "shared_loop=v" not in key(_single(4, 5000, "float32"))


def _run(k, args, shared, monkeypatch):
    monkeypatch.setattr(tb, "SHARED_LOOPS", shared)
    with kcompiler._lock:
        kcompiler._memory.clear()           # the in process artifacts are keyed by the kernel, not the source
    ck = K.compile(k, "cuda")
    n = _reduction_loops(ck.art.source.split("def kern_loop")[1])
    assert (n == 1) == shared, n            # the program under test
    out = ck(**args)
    torch.cuda.synchronize()
    return _outs(out)


def _rand(shape, dt, g, scale=3.0, shift=0.1):
    return (torch.randn(shape, generator=g) * scale + shift).to(dt).cuda()


BN_CASES = [
    # (N, C, L, g dtype, x dtype, dx dtype): the resnet18 stem, odd lengths, one chunk and a bit
    (2, 64, 12544, torch.float32, torch.bfloat16, torch.bfloat16),
    (3, 5, 12544, torch.float32, torch.float32, torch.float32),
    (1, 7, 4097, torch.bfloat16, torch.bfloat16, torch.bfloat16),
    (2, 3, 5001, torch.float32, torch.bfloat16, torch.float32),
    (1, 2, 100003, torch.bfloat16, torch.float32, torch.bfloat16),
    (5, 1, 8192, torch.float32, torch.float32, torch.bfloat16),
]
_DT = {torch.float32: "float32", torch.bfloat16: "bfloat16"}


@gpu
@pytest.mark.parametrize("case", BN_CASES, ids=[f"{c[0]}x{c[1]}x{c[2]}-{_DT[c[3]]}" for c in BN_CASES])
def test_gpu_a_shared_loop_keeps_the_bits_of_a_loop_per_sum(case, monkeypatch):
    N, C, L, gd, xd, od = case
    gen = torch.Generator().manual_seed(N * 1000 + C + L)
    args = dict(g=_rand((N, C, L), gd, gen), x=_rand((N, C, L), xd, gen),
                m=_rand((C,), torch.float32, gen, 0.5), v=_rand((C,), torch.float32, gen, 0.2, 1.0).abs(),
                w=_rand((C,), torch.float32, gen, 1.0, 0.0))
    k = _bn_backward(N, C, L, _DT[gd], _DT[xd], _DT[od])
    sep = _run(k, args, False, monkeypatch)
    one = _run(k, args, True, monkeypatch)
    assert [_bits(t) for t in sep] == [_bits(t) for t in one]
    again = _run(k, args, True, monkeypatch)
    assert [_bits(t) for t in again] == [_bits(t) for t in one]
    # a float64 check of the sums (the kernels are verified on their first call in a program)
    g64, x64 = args["g"].double(), args["x"].double()
    rs = (args["v"].double() + 1e-5).sqrt()[None, :, None]
    ref1 = (g64 * (x64 - args["m"].double()[None, :, None]) / rs).sum(-1)
    ref2 = g64.sum(-1)
    _, s1, s2 = one                     # dx, s1, s2 by name
    tol = 1e-4 * L ** 0.5
    assert torch.allclose(s1.double(), ref1, rtol=1e-4, atol=tol)
    assert torch.allclose(s2.double(), ref2, rtol=1e-4, atol=tol)


STAT_CASES = [(37, 5000, torch.float32), (16, 12544, torch.bfloat16), (3, 70001, torch.float32),
              (64, 4100, torch.bfloat16)]


@gpu
@pytest.mark.parametrize("case", STAT_CASES, ids=[f"{c[0]}x{c[1]}-{_DT[c[2]]}" for c in STAT_CASES])
def test_gpu_a_shared_loop_of_sum_max_and_min_keeps_the_bits(case, monkeypatch):
    R, L, dt = case
    gen = torch.Generator().manual_seed(R + L)
    args = dict(a=_rand((R, L), dt, gen), b=_rand((R, L), dt, gen, 2.0, -0.3))
    k = _stats(R, L, _DT[dt])
    sep = _run(k, args, False, monkeypatch)
    one = _run(k, args, True, monkeypatch)
    assert [_bits(t) for t in sep] == [_bits(t) for t in one]


def test_the_input_gradient_of_a_split_lane_norm_backward_is_in_the_reduction_loop():
    """A plan whose lane runs over H * W (_lane_split, the batch norm backward with its input
    gradient) stores its outputs over the row in the one reduction loop: the looped program has
    a single chunk loop (it had one per sum and one for the outputs)."""
    from types import SimpleNamespace as NS
    p = NS(lane_split=(1, 2), reduces=[kir.Reduce("sum", K.axis("l", 9000), kir.Const(1.0))])
    assert tb.outputs_in_reduction_loop(p)
    mx = kir.Reduce("max", K.axis("l", 9000), kir.Const(1.0))
    assert not tb.outputs_in_reduction_loop(NS(lane_split=(1, 2), reduces=[kir.Reduce("osum", mx.axis, mx.body)]))
    assert not tb.outputs_in_reduction_loop(NS(lane_split=(), reduces=p.reduces))


class _StemNet(torch.nn.Module):
    """Batch norms over 112 x 112 (the resnet18 stem's 12544 pixels) and 72 x 72 pixels: looped
    row programs with the input gradient over H * W (_lane_split)."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.c1, self.n1 = nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8)
        self.c2, self.n2 = nn.Conv2d(8, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8)
        self.fc = nn.Linear(8, 10)

    def forward(self, x):
        x = torch.relu(self.n1(self.c1(x)))
        x = torch.nn.functional.max_pool2d(x, 3, stride=2, padding=1)
        x = torch.relu(self.n2(self.c2(x))) + x
        return self.fc(x.mean(dim=(2, 3)))


def _stem_run(model, shared, data, monkeypatch, amp):
    import copy
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    monkeypatch.setattr(tb, "SHARED_LOOPS", shared)
    monkeypatch.setattr(tb, "SHARED_OUTPUT_LOOP", shared)
    with kcompiler._lock:
        kcompiler._memory.clear()
    size = data[0][0].shape[-1]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, size, size),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    kw = {"amp": T.AutocastPolicy.cuda(torch.bfloat16)} if amp else {}
    st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(0.05, momentum=0.9), params=model, **kw)
    cs = CompiledTrainStep(st, "cuda", verify="all")
    head = []
    for x, y in data:
        loss, norm, bad = cs(x.cuda(), y.cuda(), lr=0.05)
        head.append((_bits(loss), _bits(norm), bool(bad.item())))
    loops = []
    for _, s in cs.cp.plan.all_steps():
        src = getattr(getattr(getattr(s, "ck", None), "art", None), "source", None) or ""
        if s.kind == "kernel" and "def kern_loop" in src and "lane_o" in src:
            loops.append(src.split("def kern_loop")[1].count("for off"))
    return head, cs.carried_state(), loops


@gpu
@pytest.mark.parametrize("amp", [True, False], ids=["bf16_amp", "fp32"])
def test_gpu_a_norm_backward_with_one_loop_keeps_the_bits_of_a_train_step(amp, monkeypatch):
    """Every loss, gradient norm, flag and carried tensor of 3 verified SGD steps (float64 check on
    every call) is bitwise equal with the shared loops on and off."""
    torch.manual_seed(0)
    model = _StemNet()
    g = torch.Generator().manual_seed(11)
    for n in (model.n1, model.n2):
        n.running_mean.copy_(torch.randn(n.running_mean.shape, generator=g) * 0.1)
        n.running_var.copy_(torch.rand(n.running_var.shape, generator=g) + 0.5)
    model.eval()
    data = [(torch.randn(2, 3, 112, 112, generator=g), torch.randint(0, 10, (2,), generator=g)) for _ in range(3)]
    h_off, s_off, l_off = _stem_run(model, False, data, monkeypatch, amp)
    h_on, s_on, l_on = _stem_run(model, True, data, monkeypatch, amp)
    assert l_on and all(n == 1 for n in l_on) and all(n >= 2 for n in l_off), (l_off, l_on)
    assert h_off == h_on
    assert s_off.keys() == s_on.keys()
    for k in s_off:
        assert _bits(s_off[k]) == _bits(s_on[k]), k


# ---- more shapes and dtypes: layer norm and RMSNorm forward and backward, many reductions, NaN ----

def _ln_fwd_moments(R, L, dt):
    """Layer norm forward from sum(x) and sum(x * x) (one chunk loop for both), y over the row."""
    r, l = K.axis("r", R), K.axis("l", L)
    a = K.buffer("a", (R, L), dt)
    w, b = K.buffer("w", (L,), "float32"), K.buffer("b", (L,), "float32")
    x = kir.Load(a, (r, l))
    mean = kir.Reduce("sum", l, x) / float(L)
    var = kir.Reduce("sum", l, x * x) / float(L) - mean * mean
    y = (x - mean) / kir.sqrt(var + 1e-5) * kir.Load(w, (l,)) + kir.Load(b, (l,))
    return K.kernel("lnf", [K.output("y", (r, l), y, dt), K.output("mean", (r,), mean, "float32")])


def _ln_bwd(R, L, dt):
    """Layer norm backward: sum(g * w) and sum(g * w * xhat) in one loop, dx over the row reads both."""
    r, l = K.axis("r", R), K.axis("l", L)
    g, a = K.buffer("g", (R, L), dt), K.buffer("x", (R, L), dt)
    w = K.buffer("w", (L,), "float32")
    mu, rstd = K.buffer("mu", (R,), "float32"), K.buffer("rstd", (R,), "float32")
    gw = kir.Load(g, (r, l)) * kir.Load(w, (l,))
    xh = (kir.Load(a, (r, l)) - kir.Load(mu, (r,))) * kir.Load(rstd, (r,))
    s1 = kir.Reduce("sum", l, gw)
    s2 = kir.Reduce("sum", l, gw * xh)
    dx = (gw - s1 / float(L) - xh * s2 / float(L)) * kir.Load(rstd, (r,))
    return K.kernel("lnb", [K.output("dx", (r, l), dx, dt), K.output("s1", (r,), s1, "float32"),
                            K.output("s2", (r,), s2, "float32")])


def _rms_bwd(R, L, dt):
    """RMSNorm backward from sum(x * x) and sum(g * w * x) in one loop, dx over the row."""
    r, l = K.axis("r", R), K.axis("l", L)
    g, a = K.buffer("g", (R, L), dt), K.buffer("x", (R, L), dt)
    w = K.buffer("w", (L,), "float32")
    x = kir.Load(a, (r, l))
    gw = kir.Load(g, (r, l)) * kir.Load(w, (l,))
    rr = 1.0 / kir.sqrt(kir.Reduce("sum", l, x * x) / float(L) + 1e-6)
    dx = rr * gw - x * (rr * rr * rr) * kir.Reduce("sum", l, gw * x) / float(L)
    return K.kernel("rmsb", [K.output("dx", (r, l), dx, dt)])


def _many(R, L, dt, n=7):
    """Seven sums, maxima and minima of one row in one loop, each its own output."""
    r, l = K.axis("r", R), K.axis("l", L)
    a = K.buffer("a", (R, L), dt)
    x = kir.Load(a, (r, l))
    return K.kernel("many", [K.output(f"o{i}", (r,), kir.Reduce(("sum", "max", "min")[i % 3], l,
                                                                    x * float(i + 1) + float(i)), "float32")
                             for i in range(n)])


def _with_specials(t):
    flat = t.view(-1)
    flat[:: max(1, flat.numel() // 7)] = float("nan")
    flat[3:: max(1, flat.numel() // 5)] = float("inf")
    flat[5:: max(1, flat.numel() // 5)] = -float("inf")
    return t


def _loops(src):
    return src.split("def kern_loop")[1].count("for off")


def _run_switch(k, args, shared, monkeypatch):
    monkeypatch.setattr(tb, "SHARED_LOOPS", shared)
    with kcompiler._lock:
        kcompiler._memory.clear()
    ck = K.compile(k, "cuda")
    out = ck(**args)
    torch.cuda.synchronize()
    return _loops(ck.art.source), [_bits(t) for t in _outs(out)]


_F16 = torch.float16
_DT[_F16] = "float16"
ROW_CASES = [(8, 5000, torch.float32), (33, 8192, torch.bfloat16), (4, 12545, _F16), (2, 70001, torch.float32),
             (64, 4097, torch.bfloat16), (1, 4096 * 3 + 1, torch.float32), (128, 6000, torch.bfloat16)]


@gpu
@pytest.mark.parametrize("kind", ["ln_fwd", "ln_bwd", "rms_bwd", "many", "many_specials"])
@pytest.mark.parametrize("case", ROW_CASES, ids=[f"{c[0]}x{c[1]}-{_DT[c[2]]}" for c in ROW_CASES])
def test_gpu_norm_rows_and_many_reductions_keep_the_bits_in_one_loop(kind, case, monkeypatch):
    R, L, dt = case
    gen = torch.Generator().manual_seed(R * 7 + L)
    a = _rand((R, L), dt, gen, 1.0, 0.5)
    w, b = _rand((L,), torch.float32, gen, 1.0, 1.0), _rand((L,), torch.float32, gen, 0.1, 0.0)
    g = _rand((R, L), dt, gen)
    if kind == "ln_fwd":
        k, args = _ln_fwd_moments(R, L, _DT[dt]), dict(a=a, w=w, b=b)
    elif kind == "ln_bwd":
        mu, rstd = a.float().mean(-1), (a.float().var(-1, unbiased=False) + 1e-5).rsqrt()
        k, args = _ln_bwd(R, L, _DT[dt]), dict(g=g, x=a, w=w, mu=mu, rstd=rstd)
    elif kind == "rms_bwd":
        k, args = _rms_bwd(R, L, _DT[dt]), dict(g=g, x=a, w=w)
    else:
        if kind == "many_specials":
            a = _with_specials(a.cpu()).cuda()
        k, args = _many(R, L, _DT[dt]), dict(a=a)
    n_sep, sep = _run_switch(k, args, False, monkeypatch)
    n_one, one = _run_switch(k, args, True, monkeypatch)
    assert n_one < n_sep, (n_sep, n_one)           # the program under test shares a loop
    assert sep == one
    assert _run_switch(k, args, True, monkeypatch)[1] == one


@gpu
@pytest.mark.parametrize("case", [(11, 8193, torch.float32), (5, 33333, torch.bfloat16), (9, 4097, _F16)],
                         ids=["11x8193-float32", "5x33333-bfloat16", "9x4097-float16"])
def test_gpu_sum_max_min_with_nan_and_inf_keep_the_bits_in_one_loop(case, monkeypatch):
    R, L, dt = case
    gen = torch.Generator().manual_seed(L)
    a = _with_specials(torch.randn(R, L, generator=gen) * 3).to(dt).cuda()
    b = _with_specials(torch.randn(R, L, generator=gen) * 2 - 0.3).to(dt).cuda()
    k = _stats(R, L, _DT[dt])
    n_sep, sep = _run_switch(k, dict(a=a, b=b), False, monkeypatch)
    n_one, one = _run_switch(k, dict(a=a, b=b), True, monkeypatch)
    assert n_one < n_sep
    assert sep == one


class _NormNet(torch.nn.Module):
    """Two layer norms (or RMSNorms) over 5000 features: looped rows forward and backward."""

    def __init__(self, d, rms):
        super().__init__()
        nn = torch.nn
        self.inp, self.out = nn.Linear(16, d), nn.Linear(d, 10)
        self.n1, self.n2 = (nn.RMSNorm(d) if rms else nn.LayerNorm(d) for _ in range(2))

    def forward(self, x):
        y = self.n1(self.inp(x))
        return self.out(self.n2(torch.nn.functional.gelu(y) + y))


def _norm_run(model, shared, data, monkeypatch, amp, opt):
    import copy
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    monkeypatch.setattr(tb, "SHARED_LOOPS", shared)
    monkeypatch.setattr(tb, "SHARED_OUTPUT_LOOP", shared)
    with kcompiler._lock:
        kcompiler._memory.clear()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16),), dynamic_shapes=({0: Dim("B", max=64)},))
    kw = {"amp": T.AutocastPolicy.cuda(torch.bfloat16)} if amp else {}
    o = T.SGD(0.05, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3)
    cs = CompiledTrainStep(T.build_train_step(prog, T.CrossEntropy(), o, params=model, **kw), "cuda", verify="all")
    head = []
    for x, y in data:
        loss, norm, bad = cs(x.cuda(), y.cuda(), lr=0.05)
        head.append((_bits(loss), _bits(norm), bool(bad.item())))
    shared_kernels = sum(1 for _, s in cs.cp.plan.all_steps()
                         if s.kind == "kernel" and getattr(getattr(s, "ck", None), "kernel", None) is not None
                         and kcompiler._shares_a_loop(kir.canonicalize(s.ck.kernel)[0]))
    return head, cs.carried_state(), shared_kernels


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
@pytest.mark.parametrize("amp", [True, False], ids=["bf16_amp", "fp32"])
@pytest.mark.parametrize("rms", [False, True], ids=["layernorm", "rmsnorm"])
def test_gpu_layer_and_rms_norm_train_steps_keep_the_bits_with_shared_loops(rms, amp, opt, monkeypatch):
    torch.manual_seed(1)
    model = _NormNet(5000, rms)
    g = torch.Generator().manual_seed(5)
    data = [(torch.randn(9, 16, generator=g), torch.randint(0, 10, (9,), generator=g)) for _ in range(3)]
    h_off, s_off, _ = _norm_run(model, False, data, monkeypatch, amp, opt)
    h_on, s_on, n_shared = _norm_run(model, True, data, monkeypatch, amp, opt)
    assert n_shared > 0                    # the step runs kernels whose sums share a loop
    assert h_off == h_on
    assert s_off.keys() == s_on.keys()
    for k in s_off:
        assert _bits(s_off[k]) == _bits(s_on[k]), k
