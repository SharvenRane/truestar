"""A max pool's gradient winners written by the forward max pool's kernel (Lowering._pool_winner_pairs):
one window kernel stores the pooled output and each window's winner, so the gradient no longer reads
the pooled input again in a kernel of its own. Same bits as the separate winners kernel
(TRUESTAR_FUSE_SKIP=poolwin), on ties, NaN windows, infinities and padded windows, in a program and in
a compiled training step."""

import copy
import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_poolwinf_"))

from truestar.compiler import compile_program  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="multi output window kernels are formed for CUDA programs")

POOLS = [dict(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
         dict(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False),
         dict(kernel_size=[3, 2], stride=[1, 2], padding=[1, 0], dilation=[2, 1], ceil_mode=False)]


def _program(attrs, H, W, OH, OW):
    """y = max_pool2d(relu(x)), dx = relu'(x) * max_pool2d_grad(relu(x), u): a stem's pool and its
    gradient in one program, as a training step has them."""
    b = Builder("pool_winners_fused")
    x = b.input("x", torch.float32, ("B", 3, H, W))
    u = b.input("u", torch.float32, ("B", 3, OH, OW))
    r = b.op("relu", x)
    y = b.op("max_pool2d", r, **attrs)
    d = b.op("max_pool2d_grad", r, u, **attrs)
    return b.build([y, d])


def _data(attrs, seed):
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(-1, 4, (2, 3, 11, 10), generator=g).float()        # many exact ties, zeros
    x[0, 0, 0, 0] = float("nan")
    x[1, 2, 5, 5] = float("inf")
    x[1, 1, 3, 4] = -float("inf")
    y = F.max_pool2d(torch.nan_to_num(x), attrs["kernel_size"], attrs["stride"], attrs["padding"], attrs["dilation"])
    u = torch.randn(y.shape, generator=g)
    return x, u


def _same(a, b):
    return torch.equal(a.isnan(), b.isnan()) and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b)) \
        and torch.equal(torch.signbit(a), torch.signbit(b))


@pytest.mark.parametrize("attrs", POOLS)
def test_the_forward_pool_writes_the_winners_with_the_same_bits(attrs, monkeypatch):
    """Fails before: the winners are a kernel of their own (one kernel more). After: the forward
    pool's kernel writes them, one kernel fewer, every output bitwise the same."""
    x, u = _data(attrs, 0)
    prog = _program(attrs, x.shape[2], x.shape[3], u.shape[2], u.shape[3])
    xs = [x.cuda(), u.cuda()]
    monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "poolwin")
    apart = compile_program(prog, "cuda", "float32")
    want = apart(xs)
    monkeypatch.delenv("TRUESTAR_FUSE_SKIP")
    fused = compile_program(prog, "cuda", "float32")
    assert fused.num_kernels == apart.num_kernels - 1
    got = fused(xs)
    for a, b in zip(want, got):
        assert _same(a, b)
    assert all(_same(a, b) for a, b in zip(fused(xs), got))      # repeat call: same bits


class _Stem(torch.nn.Module):
    def __init__(self, c=8):
        super().__init__()
        nn = torch.nn
        self.c1, self.n1 = nn.Conv2d(3, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.n2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.fc = nn.Linear(c, 10)

    def forward(self, x):
        x = torch.relu(self.n1(self.c1(x)))
        x = torch.nn.functional.max_pool2d(x, 3, stride=2, padding=1)
        x = torch.relu(self.n2(self.c2(x))) + x
        return self.fc(x.mean(dim=(2, 3)))


def _run_steps(amp: bool, monkeypatch, skip: bool):
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.compiler import lower
    from truestar.train.compiled import CompiledTrainStep
    if skip:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "poolwin")
    else:
        monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    torch.manual_seed(0)
    m = _Stem().eval()
    g = torch.Generator().manual_seed(5)
    data = [(torch.randn(3, 3, 24, 24, generator=g), torch.randint(0, 10, (3,), generator=g)) for _ in range(3)]
    prog = ir.import_module(copy.deepcopy(m), (torch.randn(2, 3, 24, 24),), dynamic_shapes=({0: Dim("B", max=64)},))
    kw = {"amp": T.AutocastPolicy.cuda(torch.bfloat16)} if amp else {}
    st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(0.05, momentum=0.9), params=m, **kw)
    seen = []
    orig = lower.Lowering._pool_winner_pairs

    def spy(self, mat, groups, *a):
        orig(self, mat, groups, *a)
        seen.append(dict(self._poolwin_heads))
    monkeypatch.setattr(lower.Lowering, "_pool_winner_pairs", spy)
    cs = CompiledTrainStep(st, "cuda", verify="all")
    out = []
    for x, y in data:
        loss, norm, bad = cs(x.cuda(), y.cuda(), lr=0.05)
        out.append(loss.clone())
    state = cs.carried_state()
    return out, {k: v.clone() for k, v in state.items()}, seen


@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "bf16_amp"])
def test_a_train_step_with_the_fused_winners_has_the_same_bits(amp, monkeypatch):
    """Fails before: no pool forms a pair (Lowering has no _pool_winner_pairs). After: the step's
    forward pool writes the winners, every call is verified against float64 (verify="all"), and the
    losses, weights and momenta are bitwise those of the step with the separate winners kernel."""
    l0, s0, _ = _run_steps(amp, monkeypatch, skip=True)
    l1, s1, seen = _run_steps(amp, monkeypatch, skip=False)
    assert any(len(h) == 1 for h in seen)
    for a, b in zip(l0, l1):
        assert torch.equal(a, b)
    assert set(s0) == set(s1)
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k


@pytest.mark.parametrize("attrs", POOLS)
def test_the_fused_kernel_takes_the_maximum_once_and_stores_16_bit_winners(attrs, monkeypatch):
    """Fails before: the fused kernel computed each window's maximum twice (the pool's and the
    winners' own) and stored the winners as float32. After: the winners compare against the pool's
    maximum (one max loop nest) and are stored in bfloat16 (small integers, exact), the bits of
    every output unchanged (test above)."""
    monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "winrecomp")   # relu(x) stored: no inlined relu maximum in the count
    x, u = _data(attrs, 1)
    prog = _program(attrs, x.shape[2], x.shape[3], u.shape[2], u.shape[3])
    cp = compile_program(prog, "cuda", "float32")
    cp([x.cuda(), u.cuda()])
    srcs = [s.ck.source for _, s in cp.plan.all_steps()
            if s.kind == "kernel" and "max_pool2d" in s.ops() and "max_pool2d_grad" not in s.ops()]
    assert len(srcs) == 1
    src = srcs[0].split("def kern(")[1]            # the kernel, without the helper functions
    # the kernel holds one body per layout of its input (channels last when the channel stride is 1, else
    # NCHW); each body is one max loop nest, so the counts are per body and the total is twice the one
    assert src.count("\n    else:\n") == 1
    for body in src.split("\n    else:\n"):
        assert body.count("tl.maximum(") == 2        # the inner and the outer loop of one max
        assert body.count("tl.minimum(") == 2        # the winners' first maximum
        stores = [ln for ln in body.splitlines() if "tl.store(p_o" in ln]
        assert sorted(".to(tl.bfloat16)" in ln for ln in stores) == [False, True]
