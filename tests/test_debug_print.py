"""ops.debug_print: values printed from inside compiled code (2026-11-25). Each print appears once
per call with the values the caller computes, eagerly, on the float64 reference, on the compiled
CPU executor, inside loops and through gradients."""

import pytest
import torch

import truestar
from truestar import Tensor, ops

F64 = torch.float64


def body(x: Tensor[3, 4, "f64"], w: Tensor[4, 4, "f64"]) -> Tensor["f64"]:
    h = ops.tanh(x @ w)
    h = ops.debug_print(h, "h")
    return ops.sum(h * h)


def looped(x: Tensor[4, "f64"]) -> Tensor[4, "f64"]:
    for i in range(3):
        x = ops.debug_print(x * 2.0, "step")
    return x


X = torch.randn(3, 4, dtype=F64, generator=torch.Generator().manual_seed(0))
W = torch.randn(4, 4, dtype=F64, generator=torch.Generator().manual_seed(1))


def test_eager_and_reference_print_the_same_value_once():
    f = truestar.native(body)
    with truestar.debug.capture() as got:
        f.python(X, W)
    assert [lbl for lbl, _ in got] == ["h"]
    assert torch.equal(got[0][1], torch.tanh(X @ W))
    with truestar.debug.capture() as got:
        v = f(X, W)
    assert [lbl for lbl, _ in got] == ["h"]
    assert torch.allclose(got[0][1], torch.tanh(X @ W), rtol=1e-15, atol=0)
    assert float(v) == pytest.approx(float((torch.tanh(X @ W) ** 2).sum()), rel=1e-14)
    assert "debug_print" in f.ir_text()


def test_gradient_passes_through_and_prints_the_forward_value():
    f = truestar.native(body)
    with truestar.debug.capture() as got:
        _, g = truestar.grad(f, wrt="w")(X, W)
    assert [lbl for lbl, _ in got] == ["h"]
    wt = W.clone().requires_grad_()
    (torch.tanh(X @ wt) ** 2).sum().backward()
    assert torch.allclose(g, wt.grad, rtol=1e-13, atol=1e-15)


def test_loop_prints_every_iteration():
    f = truestar.native(looped)
    x = torch.arange(4, dtype=F64)
    with truestar.debug.capture() as got:
        y = f(x)
    assert [lbl for lbl, _ in got] == ["step"] * 3
    for k, (_, t) in enumerate(got):
        assert torch.equal(t, x * 2 ** (k + 1))
    assert torch.equal(y, x * 8)


def test_default_label_is_the_source_and_stdout_format(capsys):
    def f(x: Tensor[2, "f64"]) -> Tensor[2, "f64"]:
        return ops.debug_print(x + 1.0) * 1.0

    def g(x: Tensor[2, "f64"]) -> Tensor[2, "f64"]:
        return ops.debug_print(x, "s", summary=True)

    truestar.native(f)(torch.tensor([1.0, 2.0], dtype=F64))
    truestar.native(g)(torch.tensor([1.0, float("inf")], dtype=F64))
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("[truestar] x + 1.0 f64[2]: tensor([2., 3.]")
    assert out[1] == "[truestar] s f64[2]: min 1 max 1 mean 1, non finite 1"


HAVE_NUMBA = __import__("importlib").util.find_spec("numba") is not None


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs numba (the compiled CPU executor computes in real float32)")
@pytest.mark.parametrize("verify", ["off", "first"])
def test_compiled_float32_prints_the_device_value_once(verify):
    from truestar.compiler import CompiledExecutor

    def b32(x: Tensor[3, 4], w: Tensor[4, 4]) -> Tensor[()]:
        h = ops.tanh(x @ w)
        h = ops.debug_print(h, "h")
        return ops.sum(h * h)

    f = truestar.native(b32, executor=CompiledExecutor("cpu", "float32", verify=verify))
    for _ in range(2):
        with truestar.debug.capture() as got:
            v = f(X.float(), W.float())
        assert [lbl for lbl, _ in got] == ["h"], verify
        h = got[0][1]
        assert float((h.double() - torch.tanh(X @ W)).abs().max()) < 1e-6
        assert float(v) == pytest.approx(float((h.double() ** 2).sum()), rel=1e-5)


def _b32(x: Tensor[3, 4], w: Tensor[4, 4]) -> Tensor[()]:
    h = ops.tanh(x @ w)
    h = ops.debug_print(h, "h")
    return ops.sum(h * h)


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs numba (the compiled CPU executor computes in real float32)")
@pytest.mark.parametrize("keying", ["signature", "inputs"])
def test_compile_cache_runs_print_only_the_callers_values(keying, monkeypatch, tmp_path):
    """The canary run (made up inputs) prints nothing, and a second compile that replays the record
    this process verified prints its own call once (2026-11-28: the canary printed a second h)."""
    from truestar import compile_cache as CC
    from truestar.compiler import CompiledExecutor

    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "1" if keying == "signature" else "inputs")
    hits = CC.stats.hits
    for n in range(2):
        f = truestar.native(_b32, executor=CompiledExecutor("cpu", "float32", verify="first"))
        with truestar.debug.capture() as got:
            f(X.float(), W.float())
        assert [lbl for lbl, _ in got] == ["h"], (keying, n)
        assert float((got[0][1].double() - torch.tanh(X @ W)).abs().max()) < 1e-6
    assert CC.stats.hits == hits + 1, keying


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs numba (the compiled CPU executor computes in real float32)")
def test_refused_replay_prints_nothing_of_its_own(monkeypatch, tmp_path):
    """A replay whose output bits do not match the record is refused and the call is verified again:
    only that verified run prints."""
    from truestar import compile_cache as CC
    from truestar.compiler import CompiledExecutor

    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "inputs")
    f = truestar.native(_b32, executor=CompiledExecutor("cpu", "float32", verify="first"))
    f(X.float(), W.float())
    real = CC.load
    monkeypatch.setattr(CC, "load", lambda key: None if real(key) is None else dict(real(key), outputs="other"))
    mismatched = CC.stats.mismatched
    g = truestar.native(_b32, executor=CompiledExecutor("cpu", "float32", verify="first"))
    with truestar.debug.capture() as got:
        g(X.float(), W.float())
    assert CC.stats.mismatched == mismatched + 1
    assert [lbl for lbl, _ in got] == ["h"]


def test_held_prints_wait_for_release_and_silent_drops():
    from truestar.frontend import debug

    with truestar.debug.capture() as got:
        with debug.held() as kept:
            debug.emit("a", torch.ones(2))
        with debug.held():
            debug.emit("dropped", torch.ones(2))
        assert got == []
        debug.release(kept)
        with debug.muted(), debug.live(), debug.silent():
            debug.emit("canary", torch.ones(2))
    assert [lbl for lbl, _ in got] == ["a"]
