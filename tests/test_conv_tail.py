"""The momentum update of a convolution weight run in its native weight gradient's last pass
(compiler/lower.py _wgrad_groups places the update right after the gradient; runtime.ConvTailStep
hands the update's operands to conv_bwd.conv_weight_grad_tail). Same bits as storing the gradient
and running the update kernel: the gradient rounded to its dtype as stored, then the update's own
operations in its order, on every resnet18 weight gradient shape and random ones, in place or not,
and in compiled training steps (plain, checked and replayed from a CUDA graph)."""

from __future__ import annotations

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_convtail_"))

from truestar import ir  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import conv_bwd as CB  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="the native weight gradient runs on CUDA")


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


# (C, O, k, stride, H): every weight gradient of resnet18 at 56 x 56 after the stem, the stem at 224
RESNET18 = [(3, 64, 7, 2, 224), (64, 64, 3, 1, 56), (64, 128, 3, 2, 56), (64, 128, 1, 2, 56),
            (128, 128, 3, 1, 28), (128, 256, 3, 2, 28), (128, 256, 1, 2, 28), (256, 256, 3, 1, 14),
            (256, 512, 3, 2, 14), (256, 512, 1, 2, 14), (512, 512, 3, 1, 7)]


def _random_shapes(n=6, seed=3):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        C, O = (int(v) for v in torch.randint(1, 97, (2,), generator=g))
        k = int(torch.randint(1, 4, (1,), generator=g)) * 2 - 1
        s = int(torch.randint(1, 3, (1,), generator=g))
        H = int(torch.randint(k, 30, (1,), generator=g))
        out.append((C, O, k, s, H))
    return out


def _reference(x, gy, ks, st, pd, mu, eq, flag, m, w, lr):
    """The two apart: the stored gradient, then the update kernel's operations in torch (float32,
    each rounded once)."""
    g = CB.conv_weight_grad(x, gy, ks, stride=st, padding=pd)
    gf = g.float()
    first = (flag == 0.0) if eq else (flag != 0.0)
    mn = torch.where(first, gf, m * mu + gf)
    return g, mn, w - mn * lr


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", RESNET18 + _random_shapes(), ids=str)
def test_tail_has_the_bits_of_the_gradient_then_the_update(dt, shape):
    C, O, k, s, H = shape
    pd = k // 2
    N = 4 if H <= 56 else 2
    OH = (H + 2 * pd - k) // s + 1
    g0 = torch.Generator().manual_seed(C * 1000 + O)
    x = torch.randn(N, C, H, H, generator=g0).to("cuda", dt)
    gy = torch.randn(N, O, OH, OH, generator=g0).to("cuda", dt)
    m = torch.randn(O, C, k, k, generator=g0).cuda()
    w = torch.randn(O, C, k, k, generator=g0).cuda()
    lr = torch.tensor([0.0123], device="cuda")
    for eq in (True, False):
        for fv in (0.0, 1.0):
            flag = torch.tensor([fv], device="cuda")
            g, mn, wn = _reference(x, gy, (k, k), s, pd, 0.9, eq, flag, m, w, lr)
            mo, wo = torch.empty_like(m), torch.empty_like(w)
            out = CB.conv_weight_grad_tail(x, gy, (k, k), s, pd, 1, False, 0.9, eq, flag, m, w, lr, mo, wo)
            if out is None:     # this plan has no last pass (one product kernel): nothing ran
                continue
            assert _bits(out) == _bits(g)
            assert _bits(mo) == _bits(mn)
            assert _bits(wo) == _bits(wn)
            # written over the moment and the weight themselves
            m2, w2 = m.clone(), w.clone()
            out = CB.conv_weight_grad_tail(x, gy, (k, k), s, pd, 1, False, 0.9, eq, flag, m2, w2, lr, m2, w2)
            assert _bits(out) == _bits(g) and _bits(m2) == _bits(mn) and _bits(w2) == _bits(wn)


def test_tail_covers_the_resnet18_3x3_layers():
    """Every resnet18 3 x 3 weight gradient plan at batch 16 ends in an ordered sum pass, so each
    takes its update in that pass (bfloat16 and float32). A plan whose one product kernel writes the
    gradient itself (some 1 x 1 layers) has none: its update runs apart, as before."""
    for dt in (torch.float32, torch.bfloat16):
        for C, O, k, s, H in RESNET18:
            if k != 3:
                continue
            pd = k // 2
            OH = (H + 2 * pd - k) // s + 1
            x = torch.empty(16, C, H, H, device="cuda", dtype=dt)
            gy = torch.empty(16, O, OH, OH, device="cuda", dtype=dt)
            plan = CB._wgrad_planned(x, gy, (k, k), s, pd, 1, False)
            assert plan.tail_run(0.9, True, True) is not None, (dt, C, O, k, s, H)


# ----------------------------------------------------------------------------- compiled steps


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(16)
        self.c2 = nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False)
        self.c3 = nn.Conv2d(32, 32, 1, bias=False)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = torch.relu(self.b1(self.c1(x)))
        x = torch.relu(self.c2(x))
        x = torch.relu(self.c3(x))
        return self.fc(x.mean((2, 3)))


def _step(amp):
    torch.manual_seed(0)
    model = _Net().eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 3, 16, 16),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    pol = T.AutocastPolicy.cuda(torch.bfloat16) if amp else None
    return T.build_train_step(prog, T.CrossEntropy(), T.SGD(1e-2, momentum=0.9), params=model, amp=pol)


def _run(cs, steps):
    outs = []
    for q in range(steps):
        g0 = torch.Generator().manual_seed(q)
        x = torch.randn(8, 3, 16, 16, generator=g0).cuda()
        y = torch.randint(0, 10, (8,), generator=g0).cuda()
        outs.append([_bits(t) for t in cs(x, y, lr=1e-2)])
    return outs, {n: _bits(t) for n, t in cs.carried_state().items()}


def _tails(cp):
    return [s for _, s in cp.plan.all_steps() if isinstance(s, R.ConvTailStep) and s.conv is not None]


@pytest.mark.parametrize("amp", [False, True])
def test_compiled_step_same_bits_with_and_without_tails(amp, monkeypatch):
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr("truestar.compiler.lower.CONV_TAIL", False)
    off = CompiledTrainStep(_step(amp), "cuda", "float32")
    assert _tails(off.cp) == []
    monkeypatch.setattr("truestar.compiler.lower.CONV_TAIL", True)
    on = CompiledTrainStep(_step(amp), "cuda", "float32")
    checked = CompiledTrainStep(_step(amp), "cuda", "float32", verify="all")
    graph = CompiledTrainStep(_step(amp), "cuda", "float32", graph=True, warmup=2)
    assert len(_tails(on.cp)) >= 2          # the 3 x 3 weights at least
    a, sa = _run(off, 5)
    b, sb = _run(on, 5)
    c, sc = _run(checked, 3)
    d, sd = _run(graph, 5)
    assert a == b == d
    assert c == a[:3]
    for n, v in sa.items():
        assert sb[n] == v == sd[n], n
