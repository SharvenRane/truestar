"""The attention forward's log sum exp as a second output of its kernel (docs/COMPILER.md, Kernels
with several outputs; docs/history/TRAINING_LOG.md, Attention backward).

Kernel layer: a kernel [attention, log(sum_j exp(scores))] is planned as one attention program
(``triton_backend._plan_attention_lse``); the second output comes from the online softmax's running
max and sum, is checked against float64 with its own bound, and the first output keeps its bits.

Compiler: when ``attention_grad`` reads the output of a plain attention and the compiled backward
takes ``lse=``, the forward kernel stores the rows' log sum exp and the backward step receives it
(``Lowering.request_lse``). On a branch whose backward has no ``lse=`` yet, nothing is asked: the
tests below put a backward that takes it in place to exercise the path.
"""

from __future__ import annotations

import copy
import inspect
import math
import os
import tempfile

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar import kernel as K  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import attention_bwd, compile_program  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


CUDA = _has_gpu()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
BACKWARD_READS_LSE = "lse" in inspect.signature(attention_bwd.attention_grad).parameters
CHECK = {"on": True}      # the backward fixture compares the log sum exp it gets with float64


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous()
    if t.dtype.is_floating_point:       # numpy has no bfloat16: compare the raw words
        t = t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])
    return t.cpu().numpy().tobytes()


# ----------------------------------------------------------------------------- the kernel layer


def _attention_kernel(B, H, T_, D, dt="float32", causal=True, lse=True, lse_scale=None):
    q, k, v = (K.Buffer(n, (B, H, T_, D), dt) for n in ("q", "k", "v"))
    b, h, i, d = K.axis("b", B), K.axis("h", H), K.axis("i", T_), K.axis("d", D)

    def scores(j, scale):
        c = K.axis("c", D)
        s = kir.Reduce("sum", c, q[b, h, i, c] * k[b, h, j, c]) * scale
        return K.where(kir.Index(j) <= kir.Index(i), s, K.NEG_INF) if causal else s

    scale = 1.0 / math.sqrt(D)
    j, j1, j2, jl = (K.axis(n, T_) for n in ("j", "j1", "j2", "jl"))
    m = kir.Reduce("max", j1, scores(j1, scale))
    w = K.exp(scores(j, scale) - m) / kir.Reduce("sum", j2, K.exp(scores(j2, scale) - m))
    outs = [K.output("o", (b, h, i, d), kir.Reduce("sum", j, w * v[b, h, j, d]), dt)]
    if lse:
        e = K.log(kir.Reduce("sum", jl, K.exp(scores(jl, lse_scale or scale))))
        outs.append(K.output("lse", (b, h, i), e, "float32"))
    return K.kernel("att", outs)


def test_the_pair_is_planned_as_one_attention_program_only_when_the_scores_are_the_same():
    p = tb.plan(kir.canonicalize(_attention_kernel(2, 2, 64, 32))[0])
    assert p.kind == "attention" and p.lse is not None and p.lse.dtype == "float32"
    one = tb.plan(kir.canonicalize(_attention_kernel(2, 2, 64, 32, lse=False))[0])
    assert one.kind == "attention" and one.lse is None
    # a log sum exp of other scores (another scale) is not what the online softmax holds: refused,
    # never stored from the wrong running sums
    with pytest.raises(tb.Unschedulable):
        tb.plan(kir.canonicalize(_attention_kernel(2, 2, 64, 32, lse_scale=0.5))[0])
    src, _ = tb.generate(kir.canonicalize(_attention_kernel(2, 2, 64, 32))[0], {})
    # one store per place the rows finish: the unsplit program, the fused split KV merge in the main
    # kernel (the last chunk program of a decode, FUSE), and the second kernel kern_splitkv
    assert src.count("tl.log2(l0)") == 3
    main, second = src.split("def kern_splitkv")
    split_branch = main[main.index("    if KV_CHUNK > 0:"):]
    split_branch, unsplit = split_branch.split("\n    else:\n", 1)
    fused = split_branch[split_branch.index("if FUSE:"):]
    assert fused.count("tl.log2(l0)") == 1 and unsplit.count("tl.log2(l0)") == 1
    assert second.count("tl.log2(l0)") == 1
    assert "tl.log2" not in tb.generate(kir.canonicalize(_attention_kernel(2, 2, 64, 32, lse=False))[0], {})[0]


def _want_lse(q, k, D, causal):
    s = torch.matmul(q.double(), k.double().transpose(-1, -2)) / math.sqrt(D)
    if causal:
        n = s.shape[-1]
        s = s.masked_fill(~torch.ones(n, n, dtype=torch.bool, device=s.device).tril(), -math.inf)
    return torch.logsumexp(s, -1)


@gpu
@pytest.mark.parametrize("shape,dt,causal,det", [((2, 3, 100, 32), "float32", True, False),
                                                 ((1, 2, 257, 64), "float32", False, True),
                                                 ((2, 2, 96, 64), "bfloat16", True, False),
                                                 ((1, 4, 1024, 64), "float16", True, True)])
def test_attention_kernel_stores_its_log_sum_exp(shape, dt, causal, det, monkeypatch):
    """Both outputs pass the kernel's float64 check on every call (verify all), the log sum exp is
    float64's within float32, the attention output has the bits of the one output kernel, and a
    second call gives the same bits."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    B, H, T_, D = shape
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(*shape, generator=g).to(getattr(torch, dt)).cuda() for _ in range(3))
    two = K.compile(_attention_kernel(*shape, dt, causal), "cuda", deterministic=det)
    one = K.compile(_attention_kernel(*shape, dt, causal, lse=False), "cuda", deterministic=det)
    a, ref, b = two(q, k, v), one(q, k, v), two(q, k, v)
    assert set(a) == {"o", "lse"} and a["lse"].shape == shape[:3] and a["lse"].dtype == torch.float32
    assert _bits(a["o"]) == _bits(ref)
    assert _bits(a["o"]) == _bits(b["o"]) and _bits(a["lse"]) == _bits(b["lse"])
    want = _want_lse(q, k, D, causal)
    assert (a["lse"].double() - want).abs().max().item() < 2e-5 * max(1.0, want.abs().max().item())


@gpu
def test_split_kv_combine_stores_the_same_log_sum_exp(monkeypatch):
    """With the keys split into chunks the merged running max and sum give the log sum exp: checked
    against float64, and against the unsplit launch within float32."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    shape = (2, 2, 256, 32)
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(*shape, generator=g).cuda() for _ in range(3))
    plain = K.compile(_attention_kernel(*shape, causal=False), "cuda", tune=False)
    a = plain(q, k, v)
    cfg = dict(plain.launch_configs()[0][1], KV_CHUNK=64)
    split = K.compile(_attention_kernel(*shape, causal=False), "cuda", _config=cfg)
    b = split(q, k, v)
    assert split.launch_configs()[0][1]["KV_CHUNK"] == 64
    want = _want_lse(q, k, 32, False)
    for r in (a, b):
        assert (r["lse"].double() - want).abs().max().item() < 2e-5 * want.abs().max().item()
    assert torch.allclose(a["lse"], b["lse"], rtol=1e-5, atol=1e-5)


def _decode_kernel(B, H, T_, N, D, dt):
    """A decode: T_ query rows (at most tb.DECODE_ROWS) over N keys, so the keys split by the
    context length rule and the rows finish in the split KV merge, never in the unsplit program."""
    q = K.Buffer("q", (B, H, T_, D), dt)
    k, v = (K.Buffer(n, (B, H, N, D), dt) for n in ("k", "v"))
    b, h, i, d = K.axis("b", B), K.axis("h", H), K.axis("i", T_), K.axis("d", D)
    scale = 1.0 / math.sqrt(D)

    def scores(j):
        c = K.axis("c", D)
        return kir.Reduce("sum", c, q[b, h, i, c] * k[b, h, j, c]) * scale

    j, j1, j2, jl = (K.axis(n, N) for n in ("j", "j1", "j2", "jl"))
    m = kir.Reduce("max", j1, scores(j1))
    w = K.exp(scores(j) - m) / kir.Reduce("sum", j2, K.exp(scores(j2) - m))
    return K.kernel("dec", [K.output("o", (b, h, i, d), kir.Reduce("sum", j, w * v[b, h, j, d]), dt),
                            K.output("lse", (b, h, i), K.log(kir.Reduce("sum", jl, K.exp(scores(jl)))),
                                     "float32")])


@gpu
@pytest.mark.parametrize("dt,T_,N,det", [("float32", 1, 3000, False), ("float32", 4, 1000, True),
                                         ("bfloat16", 1, 5000, True), ("float16", 2, 16384, False)])
def test_both_split_kv_merges_store_the_log_sum_exp_of_float64(dt, T_, N, det, monkeypatch):
    """A decode's log sum exp, stored by the fused merge in the main kernel (FUSE) and by the second
    kernel kern_splitkv: float64's within float32 on both paths, and the two paths give the same
    bits of both outputs (the merge is the same spelled multiply adds in the same chunk order)."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    B, H, D = 2, 3, 64
    g = torch.Generator().manual_seed(N + T_)
    q = torch.randn(B, H, T_, D, generator=g).to(getattr(torch, dt)).cuda()
    k, v = (torch.randn(B, H, N, D, generator=g).to(getattr(torch, dt)).cuda() for _ in range(2))
    want = torch.logsumexp(torch.matmul(q.double(), k.double().transpose(-1, -2)) / math.sqrt(D), -1)
    got = []
    for fuse in (True, False):
        monkeypatch.setattr(tb, "FUSE_COMBINE", fuse)
        K.clear_memory_cache()
        ck = K.compile(_decode_kernel(B, H, T_, N, D, dt), "cuda", tune=False, deterministic=det)
        r = ck(q, k, v)
        L, = ck._fast.values()
        assert L.config["KV_CHUNK"] == tb.decode_kv_chunk(N) > 0
        assert bool(L.meta.get("FUSE")) == fuse and (L.post is None) == fuse
        assert torch.isfinite(r["lse"]).all()
        assert (r["lse"].double() - want).abs().max().item() < 2e-5 * max(1.0, want.abs().max().item())
        again = ck(q, k, v)                   # the tickets are back at zero: same bits again
        assert _bits(again["lse"]) == _bits(r["lse"]) and _bits(again["o"]) == _bits(r["o"])
        got.append(r)
    assert _bits(got[0]["lse"]) == _bits(got[1]["lse"]) and _bits(got[0]["o"]) == _bits(got[1]["o"])


# ----------------------------------------------------------------------------- the compiler


class Block(nn.Module):
    def __init__(self, d=64, h=4, causal=True):
        super().__init__()
        self.h, self.causal = h, causal
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


def _step(causal=True, **kw):
    torch.manual_seed(0)
    model = Block(causal=causal).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 48, 64),), dynamic_shapes=({0: Dim("B", max=16)},))
    return T.build_train_step(prog, T.MSE(), T.SGD(1e-2, momentum=0.9), params=model, **kw)


def _batch(seed, n=4):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 48, 64, generator=g).cuda(), torch.randn(n, 48, 64, generator=g).cuda()


def _lse_steps(cp):
    return [s for _, s in cp.plan.all_steps() if isinstance(s, R.MultiKernelStep) and s.spec.lse_slot is not None]


@pytest.fixture
def backward(monkeypatch):
    """A compiled backward that takes ``lse=``: the real one where it does, else this branch's with
    the argument checked and then left unused. Records, per call on real tensors, whether it got
    one, its shape and its largest distance from the float64 log sum exp of the scores."""
    real = attention_bwd.attention_grad
    calls = []

    def spy(q, k, v, o, do, scale, causal, tf32=False, lse=None):
        if q.device.type != "meta":
            err = None
            if lse is not None and CHECK["on"] and not torch.cuda.is_current_stream_capturing():   # no host read in a capture
                s = torch.matmul(q.double(), k.double().transpose(-1, -2)) * scale
                if causal:
                    n = s.shape[-1]
                    s = s.masked_fill(~torch.ones(n, n, dtype=torch.bool, device=s.device).tril(), -math.inf)
                err = (lse.double() - torch.logsumexp(s, -1)).abs().max().item()
            calls.append((lse is not None, None if lse is None else (tuple(lse.shape), lse.dtype), err))
        if BACKWARD_READS_LSE:
            return real(q, k, v, o, do, scale, causal, tf32=tf32, lse=lse)
        return real(q, k, v, o, do, scale, causal, tf32=tf32)

    monkeypatch.setattr(attention_bwd, "attention_grad", spy)
    return calls


def test_nothing_is_asked_when_the_backward_does_not_read_it(monkeypatch):
    """A backward without ``lse=`` (this branch before the merge with the one that has it), the CPU
    backend or the switch: the attention keeps one output."""
    from truestar.compiler.lower import Lowering, Options, DimTable
    prog = _step().program

    def on(**kw):
        return Lowering(prog, Options(**kw), DimTable(list(prog.symbols)), "p").lse_on()

    assert on(device="cuda") == BACKWARD_READS_LSE
    monkeypatch.setattr(attention_bwd, "attention_grad", lambda q, k, v, o, do, scale, causal, tf32=False, lse=None: None)
    assert on(device="cuda") and not on(device="cpu") and not on(device="cuda", attention_lse=False)
    monkeypatch.setenv("TRUESTAR_ATTENTION_LSE", "0")
    assert not on(device="cuda")


@gpu
@pytest.mark.parametrize("causal", [True, False])
def test_backward_receives_the_forwards_log_sum_exp(causal, backward, monkeypatch):
    """The attention kernel of a training step stores [B, H, T] float32 and the backward step gets
    it on every call, within float32 of the float64 log sum exp of the scores it belongs to. Every
    check passes on every call (verify all: the kernel's two outputs, the region check of the
    attention output, the backward against the float64 gradient, the step end to end), a second
    run gives the same bits, and without the output the step is what it was."""
    torch.backends.cuda.matmul.allow_tf32 = False
    cs = CompiledTrainStep(_step(causal), "cuda", "float32", verify="all")
    (st,) = _lse_steps(cs.cp)
    assert st.out == st.outs[0] and len(st.outs) == 2 and [v.name for v, _, _ in st.check.outs] == \
        [n.output.name for n in st.nodes if n.op == "attention"]
    again =CompiledTrainStep(_step(causal), "cuda", "float32")
    monkeypatch.setenv("TRUESTAR_ATTENTION_LSE", "0")
    off = CompiledTrainStep(_step(causal), "cuda", "float32")
    monkeypatch.delenv("TRUESTAR_ATTENTION_LSE")
    assert _lse_steps(off.cp) == [] and off.cp.num_kernels == cs.cp.num_kernels
    del backward[:]
    for k in range(3):
        x, y = _batch(k)
        a, b, c = cs(x, y, lr=1e-2), again(x, y, lr=1e-2), off(x, y, lr=1e-2)
        assert [_bits(t) for t in a] == [_bits(t) for t in b], k
        if not BACKWARD_READS_LSE:       # the argument is unused here: the same computation
            assert [_bits(t) for t in a] == [_bits(t) for t in c], k
        else:                            # read: other float32 roundings of the same quantity
            assert abs(a[0].item() - c[0].item()) < 1e-5 * max(1.0, abs(c[0].item()))
    got = [c for c in backward if c[0]]
    assert len(got) == 6 and len(backward) == 9          # cs and again, three calls each; off without
    assert all(shape == ((4, 4, 48), torch.float32) for _, shape, _ in got)
    assert max(err for _, _, err in got) < 2e-5
    for n, t in cs.carried_state().items():
        assert _bits(t) == _bits(again.carried_state()[n]), n
    assert 0.0 < cs.cp.max_region_error < 1e-4


@gpu
def test_step_with_the_second_output_replays_from_a_cuda_graph_and_is_planned_exactly(backward):
    torch.backends.cuda.matmul.allow_tf32 = False
    plain = CompiledTrainStep(_step(), "cuda", "float32")
    graph = CompiledTrainStep(_step(), "cuda", "float32", graph=True, warmup=2)
    assert len(_lse_steps(graph.cp)) == 1
    for k in range(5):
        x, y = _batch(k)
        a, b = plain(x, y, lr=1e-2), graph(x, y, lr=1e-2)
        assert [_bits(t) for t in a] == [_bits(t) for t in b], k
    assert graph._g is not None
    for n, t in plain.carried_state().items():
        assert _bits(t) == _bits(graph.carried_state()[n]), n


@gpu
def test_the_planner_knows_the_second_output_and_how_long_it_lives(backward, monkeypatch):
    """The log sum exp is planned as 4 bytes per query row, written by the attention step, read by
    the backward step and dropped right after it. Measured: the allocator's peak of the step with
    the output exceeds the step without it by exactly what the two plans differ by."""
    from truestar.ir.core import eval_dim, symbol
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setitem(CHECK, "on", False)    # the fixture's float64 check would allocate
    step = _step()

    def measured(cp):
        g = torch.Generator().manual_seed(2)
        base = []
        for v in step.program.inputs:
            if v.name in step.initial:
                t = step.initial[v.name].clone()
            elif v.name == "lr":
                t = torch.tensor(1e-2, dtype=torch.float64)
            else:
                t = torch.randn(tuple(eval_dim(d, {symbol("B"): 4}) for d in v.type.shape), generator=g)
            base.append(t.to("cuda", torch.float32) if t.dtype.is_floating_point else t.cuda())
        cp([t.clone() for t in base])
        cp([t.clone() for t in base])
        kept = [t.clone() for t in base]
        torch.cuda.synchronize()
        req0 = torch.cuda.memory_stats().get("requested_bytes.all.current", 0)
        torch.cuda.reset_peak_memory_stats()
        cp(kept)
        torch.cuda.synchronize()
        return torch.cuda.memory_stats().get("requested_bytes.all.peak", 0) - req0

    on = compile_program(step.program, "cuda", "float32", graphs="off")
    monkeypatch.setenv("TRUESTAR_ATTENTION_LSE", "0")
    off = compile_program(step.program, "cuda", "float32", graphs="off")
    monkeypatch.delenv("TRUESTAR_ATTENTION_LSE")
    (st,) = _lse_steps(on)
    assert _lse_steps(off) == [] and st.outs_sizes[1] == st.outs_sizes[0][:-1]
    steps = on.plan.steps
    (grad,) = [s for s in steps if getattr(s, "lse_slot", None) is not None and s.kind == "library"]
    assert grad.lse_slot == st.outs[1] and steps.index(grad) > steps.index(st)
    assert grad.lse_slot in on.plan.schedule.frees[steps.index(grad)]
    planned = [cp.memory_plan({"B": 4}, rounding=False).peak_bytes for cp in (on, off)]
    assert planned[0] - planned[1] in (0, 4 * 4 * 48 * 4)        # 0 when the peak lies outside its life
    assert measured(on) - measured(off) == planned[0] - planned[1]


@gpu
def test_a_program_that_recomputes_values_keeps_the_log_sum_exp_output(backward):
    """recompute= no longer turns the log sum exp output off: the recompute passes rerun the two
    output kernel whole, and the program keeps the bits of the one without recompute (before,
    the backward computed the log sum exp itself: other gradient bits, test_memory and test_remat)."""
    step = _step()
    cp = compile_program(step.program, "cuda", "float32", memory_budget="1 GiB", memory_dims={"B": 4},
                         recompute=True)
    assert len(_lse_steps(cp)) == 1 and cp.opts.attention_lse
    assert len(_lse_steps(compile_program(step.program, "cuda", "float32"))) == 1
