"""Cold compile time (docs/history/COMPILER_LOG.md, Cold compile): a dry run that compiles every kernel's Triton
binaries in one thread pool before the first call needs them, one tuning search shared by the
convolutions of a network that differ only in their epilogue, and pruned convolution candidates.
None of it may change a result bit: the binaries are the same whoever compiles them."""

import json
import os
import tempfile
import warnings

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar import kernel as K  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.kernel import triton_conv as tc  # noqa: E402
from truestar.kernel import tune  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


HAS_GPU = _has_gpu()
gpu = pytest.mark.skipif(not HAS_GPU, reason="needs CUDA and Triton")


class Block(nn.Module):
    """A resnet basic block: two 3x3 convolutions with the same operands, the second one's
    epilogue adds the residual."""

    def __init__(self, c=32):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.b2 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)

    def forward(self, x):
        return (self.b2(self.c2(self.b1(self.c1(x)).relu())) + x).relu()


def _encoder():
    torch.manual_seed(0)
    m = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True).eval()
    return m, (torch.randn(2, 24, 64, generator=torch.Generator().manual_seed(1)),)


class _Compiles:
    """Counts Triton compiles (each binary once, whichever thread compiles it)."""

    def __enter__(self):
        import triton
        self.n, self._old = 0, triton.knobs.runtime.jit_post_compile_hook

        def hook(**kw):
            self.n += 1
            return False
        triton.knobs.runtime.jit_post_compile_hook = hook
        return self

    def __exit__(self, *exc):
        import triton
        triton.knobs.runtime.jit_post_compile_hook = self._old


def _fresh(monkeypatch, tmp_path, name):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / name))
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    K.clear_memory_cache()
    tune.stats.reset()


@gpu
@pytest.mark.parametrize("tune_mode", ["off", "on"])
def test_prefetch_is_bitwise_and_compiles_each_binary_once(monkeypatch, tmp_path, tune_mode):
    """The first call with the dry run gives the bits of the first call without it, compiles the
    same number of Triton binaries (none twice), and the dry run reached every kernel. With tuning
    on, the configs are forced equal for the comparison (timing picks them otherwise)."""
    m, ins = _encoder()
    prog = ir.import_module(m, ins, name="enc")
    x = [t.cuda() for t in ins]
    monkeypatch.setenv("TRUESTAR_TUNE", tune_mode)
    outs, counts, configs = [], [], []
    for arm in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.compiler.PREFETCH", arm != "0")
        _fresh(monkeypatch, tmp_path, f"arm{arm}")
        if tune_mode == "on" and configs:       # the configs the first arm tuned, read from its cache
            import shutil
            shutil.copytree(tmp_path / "arm0" / "triton" / "tune", tmp_path / "arm1" / "triton" / "tune")
        with _Compiles() as c:
            cp = compile_program(prog, "cuda", "float32")
            outs.append(cp(x)[0])
            torch.cuda.synchronize()
        counts.append(c.n)
        configs.append(sorted(repr(st.ck.launch_configs()) for _, st in cp.plan.all_steps() if hasattr(st, "ck")))
        if arm == "1":
            assert cp.plan.prefetched == sum(1 for st in cp.plan.steps if hasattr(st, "ck"))
    assert torch.equal(outs[0], outs[1])
    if tune_mode == "off":
        assert counts[0] == counts[1]
    else:
        assert counts[1] <= counts[0]


@gpu
def test_conv_layers_share_one_search(monkeypatch, tmp_path):
    """Two convolutions with the same operands and sizes, one with a residual add in its epilogue:
    one search, the other reads its config (shape cache). 64 channels at 16 x 16: since only order free
    parameters are tuned (12-03), the 32 channel 12 x 12 block had a single candidate tile left, so
    nothing was searched and the test failed on every GPU; the search's pick is labelled "order tuned"."""
    _fresh(monkeypatch, tmp_path, "c")
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    torch.manual_seed(0)
    m = Block(64).eval()
    x = torch.randn(1, 64, 16, 16, generator=torch.Generator().manual_seed(2))
    cp = compile_program(ir.import_module(m, (x,), name="block"), "cuda", "float32")
    with torch.no_grad():
        ref = m.double()(x.double())
    out = cp([x.cuda()])[0]
    assert (out.double().cpu() - ref).abs().max().item() < 1e-4 * max(ref.abs().max().item(), 1)
    convs = [r for r in tune.stats.log if r.get("plan") == "conv"]
    assert len(convs) == 1
    srcs = [s for _, st in cp.plan.all_steps() if hasattr(st, "ck") and st.ck.plan_kind == "conv"
            for _, _, s in st.ck.launch_configs()]
    assert sorted(srcs) == ["order tuned", "shape cache"]


def test_peek_has_no_side_effects(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "p"))
    tune.stats.reset()
    key = "k" * 32
    tune.store(key, {"BLOCK": 256, "num_warps": 4}, {})
    ok = lambda c: None  # noqa: E731
    assert tune.peek(key, ok) == {"BLOCK": 256, "num_warps": 4}
    assert tune.peek("x" * 32, ok) is None
    path = tune.path_for(key)
    rec = json.loads(path.read_text())
    rec["config"]["BLOCK"] = 512                     # edited: the digest no longer matches
    path.write_text(json.dumps(rec))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert tune.peek(key, ok) is None
    assert (tune.stats.cache_hits, tune.stats.rejected) == (0, 0)


def test_conv_candidates_are_pruned_by_shape(monkeypatch):
    """At most CONV_CANDIDATES_MAX (tensor cores: _TENSOR) besides the default, no duplicates, the default first, every one
    valid (resnet18 shapes at batch 2 and 64)."""
    from truestar.kernel.ir import Axis

    class P:     # the parts of a ConvPlan candidates() reads
        kind, tf32 = "conv", False

    for cls in ("ieee", "tf32", "half"):
        monkeypatch.setattr(tc, "conv_class", lambda p, c=cls: c)
        for M, N, K_ in ((2 * 56 * 56, 64, 576), (2 * 7 * 7, 512, 4608), (2 * 112 * 112, 64, 147),
                         (64 * 28 * 28, 128, 1152), (64 * 7 * 7, 512, 4608)):
            p = P()
            p.ms, p.ns, p.chain, p.batch = (Axis("m", M),), (Axis("n", N),), (Axis("k", K_),), ()
            cands = tc.candidates(p, {})
            assert cands[0] == tc.default_config(p, {})
            cap = tc.CONV_CANDIDATES_MAX if cls == "ieee" else tc.CONV_CANDIDATES_MAX_TENSOR
            assert 2 <= len(cands) <= 1 + cap
            assert len({tuple(sorted(c.items())) for c in cands}) == len(cands)
            assert all(tc.check_config(p, {}, c) is None for c in cands)


@gpu
def test_prefetch_reaches_the_backward_pass_of_a_training_step(monkeypatch, tmp_path):
    """A conv net AdamW step (conv, batch norm, relu, max pool, linear, cross entropy): the dry run
    steps over the steps it cannot run (the loss's label gather, the max pool decisions) with zeros
    of their IR types, so the backward pass's kernels compile in the pool too. Fails on the code
    before, whose walk ended at the first such step. The step's bits with and without the dry run
    are equal (tuning off, so the configs are the same)."""
    from truestar import train as T
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                      nn.Flatten(), nn.Linear(16 * 8 * 8, 10)).eval()
    g = torch.Generator().manual_seed(3)
    x, y = torch.randn(4, 3, 16, 16, generator=g), torch.randint(0, 10, (4,), generator=g)
    st = T.build_train_step(ir.import_module(m, (x,), name="cnn"), T.CrossEntropy(), T.AdamW(1e-3), params=m)
    monkeypatch.setenv("TRUESTAR_TUNE", "off")
    results = []
    for arm in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.compiler.PREFETCH", arm != "0")
        _fresh(monkeypatch, tmp_path, f"train{arm}")
        feed = [x.cuda(), y.cuda(), torch.tensor(1e-3, device="cuda")]
        feed += [st.initial[v.name].to("cuda", torch.float32) if st.initial[v.name].is_floating_point()
                 else st.initial[v.name].cuda() for v in st.program.inputs[3:]]
        cp = compile_program(st.program, "cuda", "float32", accept_ill_conditioned=True)
        outs = cp(feed, update={3 + k: 3 + k for k in range(len(st.program.outputs) - 3)})
        torch.cuda.synchronize()
        results.append([o.detach().clone() for o in outs] + [t.detach().clone() for t in feed[3:]])
        if arm == "1":
            kernels = sum(1 for s in cp.plan.steps if hasattr(s, "ck"))
            assert cp.plan.prefetched == kernels, (cp.plan.prefetched, kernels)
    assert all(torch.equal(a, b) for a, b in zip(*results))


@gpu
def test_a_region_over_the_fixed_bar_on_cuda_is_judged_by_its_derived_bound(monkeypatch, tmp_path):
    """A fused weight gradient and AdamW update over the fixed bar on CUDA goes to the bound
    derived for the region (GroupCheck._within_derived). Before 2026-11-28 that derivation called
    the reference implementations outside the device context the region reference uses, so a
    convolution weight gradient built its padded buffer on the CPU next to CUDA operands: every
    such derivation failed with a device mismatch, was read as "no derivation", and the fixed bar
    refused correct kernels (resnet18's AdamW step at batch 8 and 32). Here the first weight_new region compare is made to
    fail (tolerance 0); the correct kernel must then be accepted by its derived bound, with every
    input of the derivation on one device."""
    from truestar import tolerance as TL
    from truestar import train as T
    from truestar.compiler import runtime as R
    _fresh(monkeypatch, tmp_path, "derived")
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 8, 3, 1, 1, bias=False), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 8 * 8, 10)).eval()
    g = torch.Generator().manual_seed(5)
    x, y = torch.randn(4, 3, 8, 8, generator=g), torch.randint(0, 10, (4,), generator=g)
    st = T.build_train_step(ir.import_module(m, (x,), name="cnnd"), T.CrossEntropy(), T.AdamW(1e-3), params=m)
    forced, devices = [], []
    real_compare, real_cr = R._compare, TL.close_report

    def compare(name, out, ref, tol, mag=None):
        if not forced and name.endswith("weight_new") and tol > 0 and mag is None:
            forced.append(name)
            return real_compare(name, out, ref, 0.0, mag)
        return real_compare(name, out, ref, tol, mag)

    def cr(fn, inputs, out, **kw):
        devices.append({t.device.type for t in inputs if isinstance(t, torch.Tensor)})
        return real_cr(fn, inputs, out, **kw)
    monkeypatch.setattr(R, "_compare", compare)
    monkeypatch.setattr(TL, "close_report", cr)
    feed = [x.cuda(), y.cuda(), torch.tensor(1e-3, device="cuda")]
    feed += [st.initial[v.name].to("cuda", torch.float32) if st.initial[v.name].is_floating_point()
             else st.initial[v.name].cuda() for v in st.program.inputs[3:]]
    cp = compile_program(st.program, "cuda", "float32", accept_ill_conditioned=True)
    cp(feed, update={3 + k: 3 + k for k in range(len(st.program.outputs) - 3)})
    assert forced and devices and all(d == {"cuda"} for d in devices), (forced, devices)
