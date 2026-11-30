"""ops.checkpoint: gradient checkpointing of straight line code (2026-11-25).

Gradients with and without checkpointing are bitwise equal on the float64 reference executor and
equal torch.autograd (with and without torch.utils.checkpoint) in float64; the compiled training
program keeps fewer bytes alive at its planned peak."""

import pytest
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as tcp

import truestar
from truestar import Tensor, nn, ops

F64 = torch.float64
DEPTH, D, H = 6, 32, 128
NET = nn.Sequential(*[nn.MLP(D, H, dtype="f64") for _ in range(DEPTH)])
NET32 = nn.Sequential(*[nn.MLP(D, H) for _ in range(DEPTH)])
BLOCK = nn.MLP(D, H, dtype="f64")
BLOCK32 = nn.MLP(D, H)


@truestar.native
def plain(p: NET.spec, x: Tensor["B", 32, "f64"]) -> Tensor["f64"]:
    h = x
    for i in range(6):
        h = h + BLOCK(p[str(i)], h)
    return ops.mean(h * h)


@truestar.native
def ckpt(p: NET.spec, x: Tensor["B", 32, "f64"]) -> Tensor["f64"]:
    h = x
    for i in range(6):
        h = h + ops.checkpoint(BLOCK, p[str(i)], h)
    return ops.mean(h * h)


@truestar.native
def plain32(p: NET32.spec, x: Tensor["B", 32]) -> Tensor[()]:
    h = x
    for i in range(6):
        h = h + BLOCK32(p[str(i)], h)
    return ops.mean(h * h)


@truestar.native
def ckpt32(p: NET32.spec, x: Tensor["B", 32]) -> Tensor[()]:
    h = x
    for i in range(6):
        h = h + ops.checkpoint(BLOCK32, p[str(i)], h)
    return ops.mean(h * h)


def _leaves(t, prefix=""):
    if isinstance(t, dict):
        for k, v in t.items():
            yield from _leaves(v, f"{prefix}{k}.")
    else:
        yield prefix[:-1], t


def _torch_block(p, h):
    return F.linear(F.gelu(F.linear(h, p["fc1"]["w"], p["fc1"]["b"])), p["fc2"]["w"], p["fc2"]["b"])


def _torch_loss(p, x, use_ckpt):
    h = x
    for i in range(DEPTH):
        blk = p[str(i)]
        if use_ckpt:
            h = h + tcp.checkpoint(_torch_block, blk, h, use_reentrant=False)
        else:
            h = h + _torch_block(blk, h)
    return (h * h).mean()


def test_ir_holds_a_custom_vjp_per_block():
    text = ckpt.ir_text()
    assert text.count("custom_vjp") >= DEPTH
    assert "custom_vjp" not in plain.ir_text()


def test_gradients_bitwise_equal_without_checkpoint_and_match_torch():
    p = NET.init(seed=3)
    x = torch.randn(5, D, dtype=F64, generator=torch.Generator().manual_seed(1))
    v0, g0 = truestar.grad(plain, wrt="p")(p, x)
    v1, g1 = truestar.grad(ckpt, wrt="p")(p, x)
    assert torch.equal(torch.as_tensor(v0), torch.as_tensor(v1))
    for (k, a), (_, b) in zip(_leaves(g0), _leaves(g1)):
        assert torch.equal(a, b), k
    for use in (False, True):
        pt = {k: {m: {n: t.clone().requires_grad_() for n, t in d.items()} for m, d in blk.items()}
              for k, blk in p.items()}
        _torch_loss(pt, x, use).backward()
        for k, a in _leaves(g1):
            blk, layer_, name = k.split(".")
            b = pt[blk][layer_][name].grad
            assert torch.allclose(a, b, rtol=1e-12, atol=1e-15), (use, k, float((a - b).abs().max()))
    assert float(ckpt.python(p, x)) == pytest.approx(float(v1), rel=1e-14)   # eager: fn(*args)


def test_compiled_peak_drops_and_float32_gradients_agree():
    from truestar.compiler import compile_program

    peaks = {}
    for name, fn in (("plain", plain32), ("ckpt", ckpt32)):
        gp = truestar.grad(fn, wrt="p").program()
        cp = compile_program(gp, "cpu", "float32")
        peaks[name] = cp.memory_plan({"B": 512}).peak_bytes
    assert peaks["ckpt"] < 0.75 * peaks["plain"], peaks
    p = NET32.init(seed=0)
    x = torch.randn(64, D, generator=torch.Generator().manual_seed(2))
    _, g0 = truestar.grad(plain32, wrt="p")(p, x)
    _, g1 = truestar.grad(ckpt32, wrt="p")(p, x)
    for (k, a), (_, b) in zip(_leaves(g0), _leaves(g1)):
        assert float((a - b).abs().max()) <= 1e-5 * max(1.0, float(b.abs().max())), k


@truestar.native
def _drop_block(w: Tensor[16, 16, "f64"], x: Tensor[4, 16, "f64"]) -> Tensor[4, 16, "f64"]:
    return ops.dropout(ops.tanh(x @ w), 0.5, True) * 2.0


@truestar.native
def drop_ckpt(w: Tensor[16, 16, "f64"], x: Tensor[4, 16, "f64"]):
    y = ops.checkpoint(_drop_block, w, x)
    return ops.sum(y), y


@truestar.native
def drop_plain(w: Tensor[16, 16, "f64"], x: Tensor[4, 16, "f64"]):
    y = _drop_block(w, x)
    return ops.sum(y), y


@pytest.mark.parametrize("fn", [drop_plain, drop_ckpt], ids=["plain", "ckpt"])
def test_random_ops_inside_replay_the_same_bits(fn):
    """The recomputed dropout draws the forward's mask again: the gradient is the analytic one for
    the mask the forward output shows (y = 4 m tanh(x w), so dL/dw = x^T (4 m (1 - tanh^2))))."""
    w = torch.randn(16, 16, dtype=F64, generator=torch.Generator().manual_seed(4))
    x = torch.randn(4, 16, dtype=F64, generator=torch.Generator().manual_seed(5))
    (_, y), g = truestar.grad(fn, wrt="w")(w, x)
    m = (y != 0).to(F64)
    assert 0 < float(m.mean()) < 1
    z = torch.tanh(x @ w)
    want = x.T @ (4 * m * (1 - z * z))
    assert torch.allclose(g, want, rtol=1e-13, atol=1e-14)


@truestar.native
def two_out(x: Tensor[4, "f64"]):
    return x, x * 2.0


def bad_ckpt(x: Tensor[4, "f64"]) -> Tensor["f64"]:
    a = ops.checkpoint(two_out, x)
    return ops.sum(a)


def test_two_outputs_refused():
    with pytest.raises(truestar.frontend.FrontendError, match="one tensor"):
        truestar.native(bad_ckpt)
