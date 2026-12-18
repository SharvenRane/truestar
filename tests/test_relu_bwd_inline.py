"""A relu backward inside its batch norm backward (compiler/lower.py _same_width16) and a channels
last activation computed again where its batch norm backward loads its convolution output
(Lowering._cl_recompute) keep the bits of a training step.

The relu's output is stored channels last for the convolution that reads it; its backward mask
was a kernel of its own, ``where(r > 0, g, 0)``, stored in 16 bits and loaded by the batch norm
backward. Now the batch norm backward computes it, and computes ``r`` from the convolution
output it loads anyway, so no kernel loads ``r`` through its channels last strides. Each rule on
against off, plain, checked and replayed from a CUDA graph, compared bit for bit over five steps
and the carried state."""

from __future__ import annotations

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_relubwd_"))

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


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="the rules are GPU kernel fusions")


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class _Net(nn.Module):
    """conv, batch norm, relu, conv, batch norm, relu over a 32 x 32 image: the first relu is read
    by the second convolution (stored channels last) and its backward feeds the first batch norm's."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(16)
        self.c2 = nn.Conv2d(16, 16, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(16)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        a = torch.relu(self.b1(self.c1(x)))
        b = torch.relu(self.b2(self.c2(a)))
        return self.fc(b.mean((2, 3)))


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


def _masks(cp):
    """Kernels that compute nothing but a relu backward mask, ``where(r > 0, g, 0)``."""
    out = []
    for _, st in cp.plan.all_steps():
        spec = getattr(st, "spec", None)
        if spec is not None and isinstance(st, R.KernelStep) and st.name.split("%")[-1].startswith("d_where"):
            out.append(st.name)
    return out


def _perm(cp):
    return [s for _, s in cp.plan.all_steps() if type(s) in (R.PermKernelStep, R.PermMultiKernelStep)]


@pytest.mark.parametrize("dt,opt", [(torch.bfloat16, "sgd"), (torch.float16, "sgd"), (torch.bfloat16, "adamw")])
def test_the_relu_backward_runs_inside_its_batch_norm_backward_with_the_same_bits(dt, opt, monkeypatch):
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr("truestar.compiler.runtime.WGRAD_STREAM", False)
    monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "reduce_same16,clrecomp")
    off = CompiledTrainStep(_step(dt, opt), "cuda", "float32")
    monkeypatch.delenv("TRUESTAR_FUSE_SKIP")
    on = CompiledTrainStep(_step(dt, opt), "cuda", "float32")
    checked = CompiledTrainStep(_step(dt, opt), "cuda", "float32", verify="all")
    graph = CompiledTrainStep(_step(dt, opt), "cuda", "float32", graph=True, warmup=2)
    assert len(_masks(on.cp)) < len(_masks(off.cp)), (_masks(off.cp), _masks(on.cp))
    assert on.cp.num_kernels < off.cp.num_kernels
    # the activation stays channels last: no reducing kernel loads it
    assert len(_perm(on.cp)) == len(_perm(off.cp)) > 0
    a, sa = _run(off, 5)
    b, sb = _run(on, 5)
    c, sc = _run(checked, 3)
    d, sd = _run(graph, 5)
    assert a == b == d
    assert c == a[:3]
    for n, v in sa.items():
        assert sb[n] == v == sd[n], n
