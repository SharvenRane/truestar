"""Channels last activations (compiler/conv_rules.act_channels_last, runtime.PermKernelStep) and the
weight gradient side stream (runtime.Plan._side_ops) keep the bits of a training step.

A 16 bit activation that a forward convolution reads over an image larger than SMALL_IMAGE is
stored [N, H, W, C] by its kernel; every reader sees the [N, C, H, W] view. A value that a
reducing kernel loads is lowered again in the plain layout (runtime.cl_conflicts). The weight
gradients and their updates run on a second stream. Each switch on against off, plain, checked
and replayed from a CUDA graph, compared bit for bit over five steps and the carried state."""

from __future__ import annotations

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_actcl_"))

from truestar import ir  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="channels last activations are a CUDA layout")


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class _Net(nn.Module):
    """A residual block over a 32 x 32 image: the stem's activation feeds a 3 x 3 convolution and the
    residual add; the block's output feeds a strided convolution and a channel mean (a reduction,
    so it stays in the plain layout)."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(16)
        self.c2 = nn.Conv2d(16, 16, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(16)
        self.c3 = nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False)
        self.fc = nn.Linear(48, 10)

    def forward(self, x):
        a = torch.relu(self.b1(self.c1(x)))
        b = torch.relu(self.b2(self.c2(a)) + a)
        c = torch.relu(self.c3(b))
        return self.fc(torch.cat([c.mean((2, 3)), b.mean((2, 3))], 1))


def _step(dt, opt="sgd"):
    torch.manual_seed(0)
    model = _Net().eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, 32, 32),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    pol = T.AutocastPolicy.cuda(dt)
    o = T.SGD(1e-2, momentum=0.9) if opt == "sgd" else T.AdamW(1e-2, weight_decay=0.01)
    return T.build_train_step(prog, T.CrossEntropy(), o, params=model, amp=pol)


def _run(cs, steps):
    outs = []
    for q in range(steps):
        g0 = torch.Generator().manual_seed(q)
        x = torch.randn(8, 3, 32, 32, generator=g0).cuda()
        y = torch.randint(0, 10, (8,), generator=g0).cuda()
        outs.append([_bits(t) for t in cs(x, y, lr=1e-2)])
    return outs, {n: _bits(t) for n, t in cs.carried_state().items()}


def _perm(cp):
    return [s for _, s in cp.plan.all_steps() if type(s) is R.PermKernelStep]


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_channels_last_and_side_stream_keep_the_bits(dt, monkeypatch):
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "actcl,cotcl")
    monkeypatch.setattr("truestar.compiler.runtime.WGRAD_STREAM", False)
    off = CompiledTrainStep(_step(dt), "cuda", "float32")
    assert _perm(off.cp) == []
    monkeypatch.delenv("TRUESTAR_FUSE_SKIP")
    monkeypatch.setattr("truestar.compiler.runtime.WGRAD_STREAM", True)
    on = CompiledTrainStep(_step(dt), "cuda", "float32")
    checked = CompiledTrainStep(_step(dt), "cuda", "float32", verify="all")
    graph = CompiledTrainStep(_step(dt), "cuda", "float32", graph=True, warmup=2)
    perm = _perm(on.cp)
    assert perm, "the stem activation is stored channels last"
    for st in perm:                     # read as [N, C, H, W], laid out [N, H, W, C]
        assert len(st.out_sizes) == 4
    assert on.cp.plan._side_ops() is not None
    a, sa = _run(off, 5)
    b, sb = _run(on, 5)
    c, sc = _run(checked, 3)
    d, sd = _run(graph, 5)
    assert a == b == d
    assert c == a[:3]
    for n, v in sa.items():
        assert sb[n] == v == sd[n], n


def test_a_reduced_activation_stays_plain(monkeypatch):
    """The block output b is loaded by its channel mean: cl_conflicts keeps it [N, C, H, W]."""
    monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    on = CompiledTrainStep(_step(torch.bfloat16), "cuda", "float32")
    plan = on.cp.plan
    perm = {s.out for s in _perm(on.cp)}
    from truestar.compiler.memory import step_io
    for _, st in plan.all_steps():
        reads, _ = step_io(st, with_check=False)
        for s in reads:
            if s in perm and isinstance(st, R.KernelStep) and getattr(st, "spec", None) is not None:
                if getattr(st.ck, "plan_kind", None) == "conv":
                    continue    # a tap convolution sums in a fixed tap and channel order (_cl_reader_ok)
                from truestar.kernel import ir as kir
                assert not any(kir.contains_reduce(o.expr) for o in st.spec.kernel.outputs), st.name


def test_adamw_weight_copies_and_the_side_stream_keep_the_bits(monkeypatch):
    """bfloat16 AdamW keeps weight copies (the default): each new copy is written over the old
    copy's buffer (memory.Schedule.into) while the convolution weight gradients and their updates
    run on the side stream (Plan._side_ops). Measured 2026-12-08 on a6712242: the copy kernels read
    the new weights a side update wrote, so they run on the main stream after the join; no side step
    writes a copy. Checked on the plan: a copy write on the side stream has no later reader, and a
    copy write on the main stream before the join takes no buffer a side step before it reads; and
    bit for bit against the serial loop, plain and replayed from a CUDA graph, over five steps and
    the carried state."""
    torch.backends.cuda.matmul.allow_tf32 = False
    from truestar.compiler.memory import step_io
    monkeypatch.setattr("truestar.compiler.runtime.WGRAD_STREAM", False)
    off = CompiledTrainStep(_step(torch.bfloat16, "adamw"), "cuda", "float32")
    monkeypatch.setattr("truestar.compiler.runtime.WGRAD_STREAM", True)
    on = CompiledTrainStep(_step(torch.bfloat16, "adamw"), "cuda", "float32")
    graph = CompiledTrainStep(_step(torch.bfloat16, "adamw"), "cuda", "float32", graph=True, warmup=2)
    assert on.step_def.weight_copies
    plan = on.cp.plan
    side = plan._side_ops()
    assert side is not None
    ops, flag, join, _ = side
    steps = [op[0] for op in ops]
    io = [step_io(st, with_check=False) for st in steps]
    copies = [i for i, st in enumerate(steps) if getattr(st, "into", None)]
    assert copies, "the copies are written over the old copies"
    for i in copies:
        for s in steps[i].into.values():
            if flag[i]:
                assert not [k for k in range(i + 1, len(steps)) if s in io[k][0]], (steps[i].name, s)
            elif i < join:
                assert not [k for k in range(i) if flag[k] and s in io[k][0]], (steps[i].name, s)
    a, sa = _run(off, 5)
    b, sb = _run(on, 5)
    d, sd = _run(graph, 5)
    assert a == b == d
    for n, v in sa.items():
        assert sb[n] == v == sd[n], n


def test_a_main_copy_written_over_a_buffer_a_side_step_reads_joins_first():
    """Guard for the rule above when the planner's choice would allow it: if a main step's new copy
    (Schedule.into) took a buffer that an earlier side step reads, the main stream must wait for
    the side stream before that step (the join moves up to it). Planted on a real plan: the first
    main step after a side step is given an into slot that the side step reads."""
    torch.backends.cuda.matmul.allow_tf32 = False
    from truestar.compiler.memory import step_io
    on = CompiledTrainStep(_step(torch.bfloat16, "adamw"), "cuda", "float32")
    plan = on.cp.plan
    ops, flag, join, _ = plan._side_ops()
    steps = [op[0] for op in ops]
    first = flag.index(True)
    m = next(k for k in range(first + 1, join) if not flag[k])
    read = sorted(step_io(steps[first], with_check=False)[0])[0]
    saved = steps[m].__dict__.get("into")
    try:
        steps[m].into = {0: read}
        plan._side = None
        _, _, join2, _ = plan._side_ops()
        assert join2 <= m, (join2, m)
    finally:
        if saved is None:
            steps[m].__dict__.pop("into", None)
        else:
            steps[m].into = saved
        plan._side = None


def _cl_pointwise(cp):
    """The pointwise kernels of a plan that load a channels last buffer (ir.Buffer.cl)."""
    from truestar.kernel import ir as kir
    out = []
    for _, st in cp.plan.all_steps():
        spec = getattr(st, "spec", None)
        if spec is None or not isinstance(st, R.KernelStep):
            continue
        k = spec.kernel
        if any(kir.contains_reduce(o.expr) for o in k.outputs):
            continue
        if any(isinstance(n, kir.Load) and n.buffer.cl for o in k.outputs for n in kir.walk(o.expr)):
            out.append(k)
    return out


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_a_pointwise_reader_of_a_channels_last_value_walks_the_channels_first(dt, monkeypatch):
    """A relu backward loads the channels last relu output next to plain gradients: its rows run
    channel fastest (triton_backend._cl_channel_row), so the [N, H, W, C] loads are contiguous
    runs. Only the order the programs and threads take the elements moves: the bits are those of
    the plain row order, plain, checked and replayed from a CUDA graph."""
    from truestar.kernel import ir as kir
    from truestar.kernel import triton_backend as tb
    torch.backends.cuda.matmul.allow_tf32 = False
    # the activation is loaded, not computed again in its readers (Lowering._cl_recompute)
    monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "clrecomp")
    monkeypatch.setattr(tb, "TRANSPOSE_CL", False)
    off = CompiledTrainStep(_step(dt), "cuda", "float32")
    monkeypatch.setattr(tb, "TRANSPOSE_CL", True)
    from truestar.kernel import compiler as kcompiler
    with kcompiler._lock:
        kcompiler._memory.clear()           # the in process artifacts are keyed by the kernel, not the source
    on = CompiledTrainStep(_step(dt), "cuda", "float32")
    checked = CompiledTrainStep(_step(dt), "cuda", "float32", verify="all")
    graph = CompiledTrainStep(_step(dt), "cuda", "float32", graph=True, warmup=2)
    ks = _cl_pointwise(on.cp)
    assert ks, "some pointwise kernel loads a channels last value"
    for k in ks:
        ck = kir.canonicalize(k)[0]
        p = tb.plan(ck)
        chans = {n.index[1] for o in ck.outputs for n in kir.walk(o.expr)
                 if isinstance(n, kir.Load) and n.buffer.cl}
        assert p.kind == "tile" and p.transposed and p.rows[-1] in chans, k.name
    a, sa = _run(off, 5)
    b, sb = _run(on, 5)
    c, sc = _run(checked, 3)
    d, sd = _run(graph, 5)
    assert a == b == d
    assert c == a[:3]
    for n, v in sa.items():
        assert sb[n] == v == sd[n], n
