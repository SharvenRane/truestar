"""G19: no estimate of the whole program's float64 working set is not "it fits". A planted raising
estimate must send the end to end reference to the CPU and name the fault (TS1655). Before
2026-11-29 it let the run onto the GPU, where Windows spills a run too big for the card into host
memory instead of failing (an 18 GB reference on a 16 GB card, the 124M GPT step)."""

import os
import tempfile
import warnings

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.ir import reference as iref  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


def _program(scale):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(32, 48), nn.Tanh(), nn.Linear(48, 16)).eval()
    with torch.no_grad():
        m[0].weight.mul_(scale)
    x = torch.randn(8, 32, generator=torch.Generator().manual_seed(1))
    return ir.import_module(m, (x,), name=f"estfault{scale}"), x


def test_a_raising_estimate_sends_the_end_to_end_run_to_the_cpu_and_is_named(monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY_DEVICE", "gpu")

    def broken(*a, **k):
        raise RuntimeError("planted estimate fault")
    monkeypatch.setattr(iref, "device_peak_bytes", broken)
    prog, x = _program(1.25)
    cp = compile_program(prog, "cuda")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        cp([x])
    assert cp.verified and cp.end_to_end_device == "cpu"
    faults = [w for w in seen if getattr(w.category, "code", "") == "TS1655"]
    assert faults and "estimate of the whole program" in str(faults[0].message)


def test_with_an_estimate_the_end_to_end_run_stays_on_the_gpu(monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY_DEVICE", "gpu")
    prog, x = _program(1.5)
    cp = compile_program(prog, "cuda")
    cp([x])
    assert cp.verified and cp.end_to_end_device.startswith("cuda")


def test_a_training_steps_noise_verdict_follows_the_same_gate(monkeypatch):
    """The float32 training step's end to end check is the noise verdict, which ran its float64 and
    float32 runs of the whole program on the GPU with no estimate asked at all (the 124M GPT step:
    5.3 GB over its entry on an 8 GB card). With the estimate raising, it must run on the CPU."""
    import truestar
    from truestar import Tensor, nn, optim
    monkeypatch.setenv("TRUESTAR_VERIFY_DEVICE", "gpu")

    def broken(*a, **k):
        raise RuntimeError("planted estimate fault")
    monkeypatch.setattr(iref, "device_peak_bytes", broken)
    net = nn.Sequential(nn.Linear(16, 40), nn.GELU(), nn.Linear(40, 5))
    # truestar.native reads the names below from this module's globals. Bind them for this test only:
    # a plain globals().update left this module's `nn` as Truestar's nn, so a later test here building
    # torch.nn.Sequential got Truestar's (the m127 reference run, ids sorted by name).
    for k, v in (("Tensor", Tensor), ("nn", nn), ("net", net)):
        monkeypatch.setitem(globals(), k, v)

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", 16], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(net(p, x), y)
    step = truestar.train_step(loss, optim.AdamW(lr=1e-3), clip=1.0, executor="cuda")
    def to(t):
        return {k: to(v) for k, v in t.items()} if isinstance(t, dict) else t.cuda()
    ts = step.init(to(net.init(seed=3)))
    ts.opt = {k: to(v) for k, v in ts.opt.items()}
    g = torch.Generator().manual_seed(4)
    x, y = torch.randn(24, 16, generator=g).cuda(), torch.randint(0, 5, (24,), generator=g).cuda()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ts, _ = step(ts, x, y)
    run = step._run
    assert getattr(run, "verified", True)
    assert run.end_to_end_device == "cpu", run.end_to_end_device
    assert any(getattr(w.category, "code", "") == "TS1655" for w in seen)
