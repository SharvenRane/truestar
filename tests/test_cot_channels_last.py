"""Channels last cotangents (compiler/conv_rules.cot_channels_last): the cotangent of a convolution's
output that the native input and weight gradients read is stored [N, H, W, C] by the kernel that
computes it when that kernel stores no row sums, so neither gradient makes its own channels last
copy. The values are the same and both gradients sum in a fixed order whatever the strides, so the
step keeps its bits: on against off
(TRUESTAR_FUSE_SKIP=cotcl), plain, checked and replayed from a CUDA graph, over five steps and the
carried state."""

from __future__ import annotations

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_cotcl_"))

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


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="channels last cotangents are a CUDA layout")


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class _Block(nn.Module):
    """A bottleneck over 16 x 16 and 8 x 8 images: 1 x 1, 3 x 3 and strided 1 x 1 convolutions whose
    output cotangents come from batch norm and relu backward kernels."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(32)
        self.c1 = nn.Conv2d(32, 16, 1, bias=False)
        self.b1 = nn.BatchNorm2d(16)
        self.c2 = nn.Conv2d(16, 16, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(16)
        self.c3 = nn.Conv2d(16, 32, 1, bias=False)
        self.b3 = nn.BatchNorm2d(32)
        self.ds = nn.Conv2d(32, 64, 1, stride=2, bias=False)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        a = torch.relu(self.b0(self.stem(x)))
        h = torch.relu(self.b1(self.c1(a)))
        h = torch.relu(self.b2(self.c2(h)))
        h = torch.relu(self.b3(self.c3(h)) + a)
        return self.fc(torch.relu(self.ds(h)).mean((2, 3)))


def _step(dt):
    torch.manual_seed(0)
    model = _Block().eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, 16, 16),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    return T.build_train_step(prog, T.CrossEntropy(), T.SGD(1e-2, momentum=0.9), params=model,
                              amp=T.AutocastPolicy.cuda(dt))


def _run(cs, steps):
    outs = []
    for q in range(steps):
        g0 = torch.Generator().manual_seed(q)
        x = torch.randn(8, 3, 16, 16, generator=g0).cuda()
        y = torch.randint(0, 10, (8,), generator=g0).cuda()
        outs.append([_bits(t) for t in cs(x, y, lr=1e-2)])
    return outs, {n: _bits(t) for n, t in cs.carried_state().items()}


def _cl_cotangents(cp):
    """Slots of channels last values that a convolution gradient reads as its cotangent."""
    perm = set()
    for _, st in cp.plan.all_steps():
        if type(st) is R.PermKernelStep:
            perm.add(st.out)
        elif type(st) is R.PermMultiKernelStep:
            perm.update(st.outs)
    got = set()
    for _, st in cp.plan.all_steps():
        if isinstance(st, R.ConvGradStep):
            g = st.in_slots[1 if st.node.op == "conv2d_weight_grad" else 0]
            if g in perm:
                got.add(g)
    return got


def _cotangents(cp):
    """{cotangent slot: (producing step, strides of the convolutions that read it)} for every value a
    convolution gradient reads as its cotangent."""
    prod = {}
    for _, st in cp.plan.all_steps():
        if isinstance(st, R.KernelStep):
            for s in (st.outs if st.outs is not None else [st.out]):
                prod[s] = st
    got = {}
    for _, st in cp.plan.all_steps():
        if isinstance(st, R.ConvGradStep):
            g = st.in_slots[1 if st.node.op == "conv2d_weight_grad" else 0]
            got.setdefault(g, (prod.get(g), set()))[1].add(st.kw["stride"])
    return got


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_channels_last_cotangents_keep_the_bits(dt, monkeypatch):
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "cotcl")
    off = CompiledTrainStep(_step(dt), "cuda", "float32")
    assert not _cl_cotangents(off.cp)
    monkeypatch.delenv("TRUESTAR_FUSE_SKIP")
    on = CompiledTrainStep(_step(dt), "cuda", "float32")
    checked = CompiledTrainStep(_step(dt), "cuda", "float32", verify="all")
    graph = CompiledTrainStep(_step(dt), "cuda", "float32", graph=True, warmup=2)
    # five cotangents (stem, c1, c2, c3, ds). The relu backward feeding the strided ds conv is a kernel
    # of its own and stores channels last; the four batch norm backward groups also store row sums
    # next to their cotangent, and Lowering._kernel_for_group keeps a group with rows NCHW
    cots = _cotangents(on.cp)
    assert len(cots) == 5
    cl = _cl_cotangents(on.cp)
    assert len(cl) == 1
    (g,) = cl
    st, strides = cots[g]
    assert type(st) is R.PermKernelStep and strides == {(2, 2)}, "the ds conv's relu backward cotangent"
    rows = [s for s in cots if s not in cl]
    assert len(rows) == 4
    for s in rows:
        st, strides = cots[s]
        assert type(st) is R.MultiKernelStep and len(st.outs) > 1 and strides == {(1, 1)}, \
            "a batch norm backward group storing row sums keeps its cotangent NCHW"
    assert len(_cotangents(off.cp)) == 5
    a, sa = _run(off, 5)
    b, sb = _run(on, 5)
    c, sc = _run(checked, 3)
    d, sd = _run(graph, 5)
    assert a == b == d
    assert c == a[:3]
    for n, v in sa.items():
        assert sb[n] == v == sd[n], n


def test_a_float32_step_keeps_plain_cotangents():
    """Only 16 bit cotangents are stored channels last (the float32 input gradient may take Winograd,
    which reads NCHW)."""
    torch.manual_seed(0)
    model = _Block().eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, 16, 16),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    stp = T.build_train_step(prog, T.CrossEntropy(), T.SGD(1e-2, momentum=0.9), params=model)
    cs = CompiledTrainStep(stp, "cuda", "float32")
    assert not _cl_cotangents(cs.cp)
