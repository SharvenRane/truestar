"""Video diffusion transformers through the torch importer: Wan 2.1 / 2.2 and LTX-Video built from
diffusers config classes in code (random weights, nothing downloaded). Forward against PyTorch in
float64, one training step's gradients against torch.autograd in float64, and a float32 CPU compile
whose first call passes its float64 check. Runs where diffusers is installed (the coverage venv,
docs/MODEL_COVERAGE.md "Video diffusion transformers")."""

import os
import sys

import pytest
import torch

# a machine whose test env cannot take diffusers names a separate install folder here (the G14 queue:
# TRUESTAR_TEST_EXTRA_SITE=C:/tsx/dit03), so the shared env is never changed
if os.environ.get("TRUESTAR_TEST_EXTRA_SITE"):
    sys.path.insert(0, os.environ["TRUESTAR_TEST_EXTRA_SITE"])
diffusers = pytest.importorskip("diffusers")

from truestar import ir  # noqa: E402
from truestar.ir.autodiff import grad  # noqa: E402
from truestar.testing_video import VIDEO_FLOW_MODELS, build_video_flow_model  # noqa: E402

NAMES = sorted(VIDEO_FLOW_MODELS)


def _rel(got, want):
    scale = want.abs().max().item() or 1.0
    return (got.double() - want.double()).abs().max().item() / scale


_PROGRAMS = {}


def _program(name):
    if name not in _PROGRAMS:
        m, args = build_video_flow_model(name, seed=0)
        m64 = m.double()
        a64 = tuple(a.double() if a.is_floating_point() else a for a in args)
        _PROGRAMS[name] = (m64, a64, ir.import_module(m64, a64))
    return _PROGRAMS[name]


@pytest.mark.parametrize("name", NAMES)
def test_video_flow_imports_and_matches_pytorch_float64(name):
    m64, _, prog = _program(name)
    _, xs = build_video_flow_model(name, seed=1)
    xs = tuple(x.double() if x.is_floating_point() else x for x in xs)
    got = ir.run(prog, *xs)
    got = got[0] if isinstance(got, (list, tuple)) else got
    with torch.no_grad(), ir.reference.exact_float32_casts():
        want = m64(*xs)
    assert got.shape == want.shape
    assert _rel(got, want) < 1e-12, (name, _rel(got, want))


@pytest.mark.parametrize("name", NAMES)
def test_video_flow_training_step_gradients_match_torch_autograd(name):
    """The gradient of a random projection of the predicted velocity with respect to every trainable
    weight, against torch.autograd, both float64 (bar 1e-10 of the largest gradient entry)."""
    m64, _, prog = _program(name)
    _, xs = build_video_flow_model(name, seed=3)
    xs = tuple(x.double() if x.is_floating_point() else x for x in xs)
    sd = m64.state_dict(keep_vars=True)
    params = {v.name: sd[v.name] for v in prog.params
              if v.name in sd and isinstance(sd[v.name], torch.nn.Parameter) and sd[v.name].requires_grad}
    names = list(params)
    assert {id(p) for p in params.values()} == {id(p) for p in m64.parameters() if p.requires_grad}
    out0 = ir.run(prog, *xs)
    out0 = (out0 if isinstance(out0, (list, tuple)) else [out0])[0]
    cot = torch.randn(out0.shape, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    got = ir.run(grad(prog, wrt=names, of=[0], seed="input"), *xs, cot)[len(prog.outputs):]
    m64.zero_grad(set_to_none=True)
    with ir.reference.exact_float32_casts():
        m64(*xs).backward(cot)
    scale = max(params[n].grad.abs().max().item() for n in names if params[n].grad is not None)
    worst = 0.0
    for n, g in zip(names, got):
        want = params[n].grad
        want = torch.zeros_like(g) if want is None else want
        worst = max(worst, (g - want).abs().max().item() / scale)
    assert worst < 1e-10, (name, worst)


@pytest.mark.parametrize("name", NAMES)
def test_video_flow_compiles_on_cpu_float32_and_passes_its_first_call_check(name):
    pytest.importorskip("numba")
    from truestar.compiler import compile_program

    _, _, prog = _program(name)
    cp = compile_program(prog, "cpu", "float32")
    _, xs = build_video_flow_model(name, seed=2)
    cp(list(xs))
    assert cp.verified
    assert cp.report.fallbacks == [], cp.report.fallbacks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", NAMES)
def test_video_flow_compiles_on_cuda_first_call_checked_and_bitwise_across_reruns(name):
    """float32 on the GPU: the first call passes its float64 check with no fallback, and a second
    compile of the same program run on the same inputs gives the same bits (and so does a rerun)."""
    from truestar.compiler import compile_program

    _, _, prog = _program(name)
    _, xs = build_video_flow_model(name, seed=2)
    xs = [x.cuda() for x in xs]
    outs = []
    for _ in range(2):
        cp = compile_program(prog, "cuda", "float32")
        a = cp(list(xs))
        b = cp(list(xs))
        a = a[0] if isinstance(a, (list, tuple)) else a
        b = b[0] if isinstance(b, (list, tuple)) else b
        assert cp.verified and cp.report.fallbacks == [], cp.report.fallbacks
        assert torch.equal(a, b)
        outs.append(a)
    assert torch.equal(outs[0], outs[1])
