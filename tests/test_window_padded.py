"""An elementwise value stored only because pooling reads it at strided indices is computed inside
its window kernel readers (Lowering._window_padded): resnet18's stem batch norm and relu are read
by the forward max pool (which writes the winners too) and by the pool gradient's relu backward,
each computing it from the convolution output, with the pool's pad outside the input (_padded).
Same bits as the stored value (TRUESTAR_FUSE_SKIP=winrecomp), on ties, zeros of both signs, NaN,
infinities and padded windows, in a program and in compiled training steps."""

import copy
import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_winpad_"))

from truestar.compiler import compile_program, lower as _lower  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402

# the rules as defined, captured once: each run's spy wraps these, not the spy of a run before it
_WINDOW_PADDED = _lower.Lowering._window_padded
_RECOMPUTABLE_CHANNEL = _lower.Lowering._recomputable_channel
_CL_RECOMPUTE = _lower.Lowering._cl_recompute


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="window kernels with an inlined operand are formed for CUDA programs")

POOLS = [dict(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
         dict(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False),
         dict(kernel_size=[3, 2], stride=[1, 2], padding=[1, 0], dilation=[2, 1], ceil_mode=False)]


def _program(attrs, H, W, OH, OW):
    """r = relu(x * s + t) with s, t per channel; y = max_pool2d(r) and max_pool2d_grad(r, u):
    r is read at strided indices by both pool rules, each a window kernel."""
    b = Builder("window_padded")
    x = b.input("x", torch.float32, ("B", 3, H, W))
    s = b.input("s", torch.float32, (1, 3, 1, 1))
    t = b.input("t", torch.float32, (1, 3, 1, 1))
    u = b.input("u", torch.float32, ("B", 3, OH, OW))
    r = b.op("relu", b.op("add", b.op("mul", x, s), t))
    y = b.op("max_pool2d", r, **attrs)
    d = b.op("max_pool2d_grad", r, u, **attrs)
    return b.build([y, d])


def _data(attrs, seed):
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(-2, 4, (2, 3, 11, 10), generator=g).float()        # many exact ties and zeros
    x[0, 1, 2, 3] = -0.0
    x[0, 0, 0, 0] = float("nan")
    x[1, 2, 5, 5] = float("inf")
    x[1, 1, 3, 4] = -float("inf")
    s = torch.tensor([1.5, -1.0, 0.0]).reshape(1, 3, 1, 1)      # a negative scale and a zero scale (inf * 0)
    t = torch.tensor([-0.5, 0.25, -0.0]).reshape(1, 3, 1, 1)
    y = F.max_pool2d(torch.nan_to_num(x), attrs["kernel_size"], attrs["stride"], attrs["padding"], attrs["dilation"])
    u = torch.randn(y.shape, generator=g)
    return x, s, t, u


def _same(a, b):
    return torch.equal(a.isnan(), b.isnan()) and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b)) \
        and torch.equal(torch.signbit(a), torch.signbit(b))


@pytest.mark.parametrize("attrs", POOLS)
def test_pool_readers_compute_the_value_with_the_same_bits(attrs, monkeypatch):
    """Fails before: r is stored by a kernel of its own (one kernel more). After: both window
    kernels compute it from x, padded outside the input; every output is bitwise the same."""
    x, s, t, u = _data(attrs, 0)
    prog = _program(attrs, x.shape[2], x.shape[3], u.shape[2], u.shape[3])
    xs = [x.cuda(), s.cuda(), t.cuda(), u.cuda()]
    monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "winrecomp")
    apart = compile_program(prog, "cuda", "float32")
    want = apart(xs)
    monkeypatch.delenv("TRUESTAR_FUSE_SKIP")
    fused = compile_program(prog, "cuda", "float32")
    # an unpadded pool whose windows do not overlap reads r at plain indices: r was never stored
    assert fused.num_kernels == apart.num_kernels - (1 if attrs["padding"] else 0)
    got = fused(xs)
    for a, b in zip(want, got):
        assert _same(a, b)
    assert all(_same(a, b) for a, b in zip(fused(xs), got))      # repeat call: same bits


def test_the_padded_read_gives_the_pad_outside_and_the_value_inside():
    """_padded on its own: an operand that is 0 or 1 inside the input still reads as itself there
    (the two probe loads agree), and only an index outside reads the pad."""
    from truestar import kernel as K
    from truestar.compiler.lower import Lowering
    from truestar.kernel import ir as kir
    buf = K.Buffer("bx", (5,), "float32")
    i = K.axis("i", 4)
    u = K.axis("u", 3)
    idx = (K.strided([kir.Term(i, 2, 1, 1), kir.Term(u, 1, 1, 1)], -1),)
    e = K.relu(kir.Load(buf, idx, 0.0) * 2.0)
    out = Lowering._padded(None, e, idx, float("-inf"))
    loads = [n for n in kir.walk(out) if isinstance(n, kir.Load)]
    assert {n.pad for n in loads} == {0.0, 1.0}
    with pytest.raises(kir.IRError):
        Lowering._padded(None, K.relu(kir.Load(buf, (K.strided([kir.Term(i, 2, 1, 1)], -1),), 0.0)), idx, 0.0)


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


def _run_steps(dtype, monkeypatch, skip: bool):
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.compiler import lower
    from truestar.train.compiled import CompiledTrainStep
    if skip:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "winrecomp")
    else:
        monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    torch.manual_seed(0)
    m = _Stem().eval()
    with torch.no_grad():
        for n in (m.n1, m.n2):          # batch norm statistics that are not the identity
            n.running_mean.uniform_(-0.5, 0.5)
            n.running_var.uniform_(0.5, 2.0)
            n.weight.uniform_(-1.0, 1.5)
            n.bias.uniform_(-0.5, 0.5)
    g = torch.Generator().manual_seed(5)
    data = [(torch.randn(3, 3, 24, 24, generator=g), torch.randint(0, 10, (3,), generator=g)) for _ in range(3)]
    prog = ir.import_module(copy.deepcopy(m), (torch.randn(2, 3, 24, 24),), dynamic_shapes=({0: Dim("B", max=64)},))
    kw = {"amp": T.AutocastPolicy.cuda(dtype)} if dtype != torch.float32 else {}
    st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(0.05, momentum=0.9), params=m, **kw)
    seen = []
    orig = _WINDOW_PADDED

    def spy(self, mat):
        out = orig(self, mat)
        seen.append(len(self._padwrap))
        return out
    monkeypatch.setattr(lower.Lowering, "_window_padded", spy)
    cs = CompiledTrainStep(st, "cuda", verify="all")
    out = []
    for x, y in data:
        loss, norm, bad = cs(x.cuda(), y.cuda(), lr=0.05)
        out.append(loss.clone())
    state = cs.carried_state()
    return out, {k: v.clone() for k, v in state.items()}, seen


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16_amp", "fp16_amp"])
def test_a_train_step_computing_the_stem_relu_in_its_pools_has_the_same_bits(dtype, monkeypatch):
    """Fails before: no value is computed in its window readers (Lowering has no _window_padded).
    After: the stem's batch norm and relu are (one value, checked by a spy), every call is
    verified against float64 (verify="all"), and the losses, weights and momenta are bitwise those
    of the step that stores the value."""
    l0, s0, seen0 = _run_steps(dtype, monkeypatch, skip=True)
    l1, s1, seen = _run_steps(dtype, monkeypatch, skip=False)
    assert seen0 and all(n == 0 for n in seen0)
    assert any(n >= 1 for n in seen)
    for a, b in zip(l0, l1):
        assert torch.equal(a, b)
    assert set(s0) == set(s1)
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k


class _Block(torch.nn.Module):
    """A stem and one basic block: the block's first relu is stored in float32 only for the
    backward's relu mask in a mixed precision step (Lowering._recomputable_channel)."""

    def __init__(self, c=8):
        super().__init__()
        nn = torch.nn
        self.c0, self.n0 = nn.Conv2d(3, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c1, self.n1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.n2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.fc = nn.Linear(c, 10)

    def forward(self, x):
        x = torch.relu(self.n0(self.c0(x)))
        y = torch.relu(self.n1(self.c1(x)))
        x = torch.relu(self.n2(self.c2(y)) + x)
        return self.fc(x.mean(dim=(2, 3)))


def _run_block(dtype, monkeypatch, skip: bool, low_result: bool = False, rule: str = "chanrecomp", c: int = 8, hw: int = 16):
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.compiler import lower
    from truestar.train.compiled import CompiledTrainStep
    # low_result False: the 0.4 policy, the block's relu is float32 (chanrecomp's case); True: the
    # default AutocastPolicy.cuda, its batch norm result and relu are 16 bit
    monkeypatch.setenv("TRUESTAR_BN_LOW_RESULT", "1" if low_result else "0")
    if skip:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", rule)
    else:
        monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    torch.manual_seed(1)
    m = _Block(c).eval()
    with torch.no_grad():
        for n in (m.n0, m.n1, m.n2):
            n.running_mean.uniform_(-0.5, 0.5)
            n.running_var.uniform_(0.5, 2.0)
            n.weight.uniform_(-1.0, 1.5)
            n.bias.uniform_(-0.5, 0.5)
    g = torch.Generator().manual_seed(6)
    data = [(torch.randn(4, 3, hw, hw, generator=g), torch.randint(0, 10, (4,), generator=g)) for _ in range(3)]
    prog = ir.import_module(copy.deepcopy(m), (torch.randn(2, 3, hw, hw),), dynamic_shapes=({0: Dim("B", max=64)},))
    st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(0.05, momentum=0.9), params=m,
                            amp=T.AutocastPolicy.cuda(dtype))
    fired = []
    orig = _RECOMPUTABLE_CHANNEL

    def spy(self, lv, readers, mat):
        out = orig(self, lv, readers, mat)
        if out:
            fired.append(lv.id)
        return out
    monkeypatch.setattr(lower.Lowering, "_recomputable_channel", spy)
    again = []
    orig_cl = _CL_RECOMPUTE

    def spy_cl(self, mat):
        orig_cl(self, mat)
        again.extend(sorted(self._recomp_cands))
    monkeypatch.setattr(lower.Lowering, "_cl_recompute", spy_cl)
    cs = CompiledTrainStep(st, "cuda", verify="all")
    out = []
    for x, y in data:
        loss, norm, bad = cs(x.cuda(), y.cuda(), lr=0.05)
        out.append(loss.clone())
    state = cs.carried_state()
    return out, {k: v.clone() for k, v in state.items()}, fired, cs.cp.num_kernels, again


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16_amp", "fp16_amp"])
def test_a_mixed_step_recomputing_the_block_relu_has_the_same_bits(dtype, monkeypatch):
    """Fails before: Lowering has no _recomputable_channel, the block's float32 relu is stored.
    After: the rule fires, the plan has no more kernels than before, every call is verified
    against float64, and the losses, weights and momenta are bitwise those of the step that
    stores it (TRUESTAR_FUSE_SKIP=chanrecomp)."""
    l0, s0, f0, k0, _ = _run_block(dtype, monkeypatch, skip=True)
    l1, s1, f1, k1, _ = _run_block(dtype, monkeypatch, skip=False)
    assert not f0 and f1
    assert k1 <= k0
    for a, b in zip(l0, l1):
        assert torch.equal(a, b)
    assert set(s0) == set(s1)
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16_amp", "fp16_amp"])
def test_a_mixed_step_with_a_16_bit_block_relu_computes_it_again_where_its_operand_is_loaded(dtype, monkeypatch):
    """The default AutocastPolicy.cuda rounds the batch norm result to 16 bits, so the block's relu
    is the 16 bit input of the next convolution: a product reads it, so it is stored and
    _recomputable_channel (a float32 relu stored only for the backward's mask) has nothing to do.
    The path that replaced it: Lowering._cl_recompute computes the stored 16 bit relu again in the
    backward kernel that loads the convolution output anyway. Fails before (no _cl_recompute);
    after, the rule fires, the plan has no more kernels than with it skipped
    (TRUESTAR_FUSE_SKIP=clrecomp), every call is verified against float64, and the losses,
    weights and momenta are bitwise those of the skipped step."""
    l0, s0, f0, k0, a0 = _run_block(dtype, monkeypatch, skip=True, low_result=True, rule="clrecomp", c=16, hw=32)
    l1, s1, f1, k1, a1 = _run_block(dtype, monkeypatch, skip=False, low_result=True, rule="clrecomp", c=16, hw=32)
    assert not f0 and not f1
    assert not a0 and a1
    assert k1 <= k0
    for a, b in zip(l0, l1):
        assert torch.equal(a, b)
    assert set(s0) == set(s1)
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k
