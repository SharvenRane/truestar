"""Lumen E1 on a GPU: PTX tile kernels bitwise equal to the Triton backend, device bits equal to
the spec emulator where the semantics are fully declared, the translation validator catches
seeded miscompiles, and the opt in routing hook. Skipped without CUDA."""
import re

import numpy as np
import pytest
import torch

from truestar import kernel as K, lumen
from truestar.lumen import driver, validate
from truestar.lumen.errors import DriverError, ValidationError

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available() or not driver.available(),
                                 reason="needs CUDA and the CUDA driver library"),
              pytest.mark.skipif(torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0),
                                 reason="Lumen row kernels use max.NaN and bf16 PTX (sm_80 or newer); older "
                                        "GPUs refuse them with TS1600 and Triton runs the kernel "
                                        "(tests/test_lumen_sm75.py)")]

TD = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def _kern(name, dt="float32"):
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N), dt); w = K.buffer("w", (N,), dt); b = K.buffer("b", (N,), dt)
    i, j = K.axis("i", M), K.axis("j", N)
    r1, r2 = K.axis("r1", N), K.axis("r2", N)
    v = x[i, j]
    if name == "softmax":
        e = K.softmax_weight(v * 0.125, over=j)
    elif name == "layernorm":
        mean = K.reduce_sum(r1, x[i, r1]) / K.dim(N)
        d = x[i, r2] - mean
        var = K.reduce_sum(r2, d * d) / K.dim(N)
        e = (v - mean) * K.rsqrt(var + 1e-5) * w[j] + b[j]
    elif name == "rmsnorm":
        e = v * K.rsqrt(K.reduce_sum(r1, x[i, r1] * x[i, r1]) / K.dim(N) + 1e-6) * w[j]
    elif name == "rowsum":
        return K.kernel(name, [K.output("y", (i,), K.reduce_sum(r1, x[i, r1] * 2.0 + 1.0), "float32")])
    elif name == "sumsq":
        return K.kernel(name, [K.output("y", (i,), K.reduce_sum(r1, x[i, r1] * x[i, r1] - 0.5), "float32")])
    elif name == "rowmax":
        return K.kernel(name, [K.output("y", (i,), K.reduce_max(r1, K.abs_(x[i, r1])), "float32")])
    elif name == "silu":
        e = v * K.sigmoid(v)
    elif name == "affine":
        e = K.relu(v * w[j] + b[j]) - v * 0.25
    else:
        raise KeyError(name)
    return K.kernel(name, [K.output("y", (i, j), e, dt)])


def _inputs(k, m, n, dt, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    for b in k.inputs:
        shape = (m, n) if len(b.shape) == 2 else (n,)
        t = torch.randn(*shape, device="cuda", generator=g) * 3
        out[b.name] = t.to(TD[b.dtype])
    return out


def _bits(t):
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _triton(k, ins):
    r = K.compile(k, "cuda", tune=False)(**ins)
    return r if not isinstance(r, dict) else r["y"]


# rows x cols: single pass aligned (v > 1) and unaligned (v = 1), looped above 4096
SHAPES = [(64, 1024), (37, 1000), (16, 4096), (8, 9000), (4, 20000), (300, 16)]


@pytest.mark.parametrize("name", ["softmax", "layernorm", "rmsnorm", "rowsum", "sumsq", "rowmax",
                                  "silu", "affine"])
@pytest.mark.parametrize("shape", SHAPES)
def test_bitwise_equal_to_triton_float32(name, shape):
    # since every Triton launch pins enable_fp_fusion=False the looped aligned layer norm
    # matches too; a looped row whose length is not a multiple of 16 still differs (section 7a)
    if name in ("layernorm", "rmsnorm") and shape[1] > 4096 and shape[1] % 16:
        pytest.skip("looped unaligned norm rows: documented divergence (docs/LUMEN.md 7a)")
    k = _kern(name)
    ins = _inputs(k, *shape, "float32")
    a = _triton(k, ins)
    b = lumen.compile(k)(**ins)["y"]
    assert torch.equal(_bits(a), _bits(b))


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
@pytest.mark.parametrize("name", ["softmax", "layernorm", "rmsnorm", "silu"])
@pytest.mark.parametrize("shape", [(64, 768), (33, 1000), (8, 6000)])
def test_bitwise_equal_to_triton_half(dt, name, shape):
    k = _kern(name, dt)
    ins = _inputs(k, *shape, dt, seed=1)
    a = _triton(k, ins)
    b = lumen.compile(k)(**ins)["y"]
    assert torch.equal(_bits(a), _bits(b))


@pytest.mark.parametrize("name", ["rowsum", "sumsq", "rowmax", "affine"])
@pytest.mark.parametrize("shape", [(64, 1024), (37, 1000), (4, 20000)])
def test_device_equals_spec_emulator(name, shape):
    """Fully declared programs (add, mul, fma, max, select): device bits == CPU spec bits."""
    k = _kern(name)
    ins = _inputs(k, *shape, "float32", seed=2)
    lk = lumen.compile(k)
    dev = lk(**ins)["y"].cpu().numpy()
    want, exact = lk.spec({n: t.cpu().numpy() for n, t in ins.items()})
    assert exact
    np.testing.assert_array_equal(dev.view(np.int32), want["y"].astype(np.float32).view(np.int32))
    ref = lk.reference({n: t.cpu().numpy() for n, t in ins.items()})["y"]
    assert np.max(np.abs(ref - dev)) <= 1e-3 * max(1.0, np.max(np.abs(ref)))


def test_native_programs_report_not_exact():
    k = _kern("softmax")
    ins = _inputs(k, 8, 1000, "float32")
    lk = lumen.compile(k)
    dev = lk(**ins)["y"].cpu().numpy()
    want, exact = lk.spec({n: t.cpu().numpy() for n, t in ins.items()})
    assert not exact                        # ex2.approx and div.full have no bit model
    np.testing.assert_allclose(dev, want["y"], rtol=1e-5, atol=1e-7)


# ------------------------------------------------------------------ translation validator


def _compiled(name, shape):
    k = _kern(name)
    lk = lumen.compile(k)
    lk(**_inputs(k, *shape, "float32"))
    return lk, lk.last.sched, lk.last.ptx


def _shfl_swap(ptx):
    lines = ptx.splitlines()
    idx = [i for i, l in enumerate(lines) if "shfl.sync.bfly" in l]
    a, b = idx[0], idx[1]
    da = re.search(r", (\d+), 31", lines[a]).group(1)
    db = re.search(r", (\d+), 31", lines[b]).group(1)
    lines[a] = lines[a].replace(f", {da}, 31", f", {db}, 31")
    lines[b] = lines[b].replace(f", {db}, 31", f", {da}, 31")
    return "\n".join(lines)


def _leaf_swap(ptx):
    """Use one element twice in a thread's fold (and drop another)."""
    lines = ptx.splitlines()
    leaves = [l.split()[3] for l in lines if l.strip().startswith("// @leaf 0")]
    i = next(i for i, l in enumerate(lines) if "add.rn.f32" in l and leaves[2] in l)
    lines[i] = lines[i].replace(leaves[2], leaves[1])
    return "\n".join(lines)


def _smem_swap(ptx):
    lines = ptx.splitlines()
    idx = [i for i, l in enumerate(lines) if "ld.shared.f32" in l]
    a, b = idx[1], idx[2]
    ra = re.search(r"\[(.*)\]", lines[a]).group(1)
    rb = re.search(r"\[(.*)\]", lines[b]).group(1)
    lines[a] = lines[a].replace(f"[{ra}]", f"[{rb}]")
    lines[b] = lines[b].replace(f"[{rb}]", f"[{ra}]")
    return "\n".join(lines)


def _bare(ptx):
    return ptx.replace("add.rn.f32", "add.f32", 1)


def _seq_reorder(ptx):
    """Fold the second element in last: ((x0 + x2) + ...) + x1."""
    lines = ptx.splitlines()
    leaves = [l.split()[3] for l in lines if l.strip().startswith("// @leaf 0")]
    adds = [i for i, l in enumerate(lines) if "add.rn.f32" in l]
    first = next(i for i in adds if leaves[0] in lines[i] and leaves[1] in lines[i])
    second = next(i for i in adds if i > first and leaves[2] in lines[i])
    lines[first] = lines[first].replace(leaves[1], leaves[2])
    lines[second] = lines[second].replace(leaves[2], leaves[1])
    return "\n".join(lines)


@pytest.mark.parametrize("shape", [(64, 1024), (37, 1000), (4, 20000)])
@pytest.mark.parametrize("mut", [_shfl_swap, _leaf_swap, _smem_swap, _bare, _seq_reorder])
def test_validator_catches_seeded_miscompiles(shape, mut):
    lk, sched, ptx = _compiled("rowsum", shape)
    validate.check_tile(lk.prog, sched, ptx)          # the clean PTX passes
    with pytest.raises(ValidationError, match="TS1603"):
        validate.check_tile(lk.prog, sched, mut(ptx))


def test_validator_passes_every_clean_kernel():
    for name in ("softmax", "layernorm", "rmsnorm", "rowmax"):
        for shape in ((64, 1024), (37, 1000), (4, 20000)):
            lk, sched, ptx = _compiled(name, shape)
            validate.check_tile(lk.prog, sched, ptx)


def test_bad_ptx_raises_ts1605():
    with pytest.raises(DriverError, match="TS1605"):
        driver.Module(".version 8.0\n.target sm_80\n.address_size 64\nthis is not ptx")


# ------------------------------------------------------------------ routing hook


def test_routing_hook(monkeypatch):
    monkeypatch.setenv("TRUESTAR_LUMEN", "1")
    k = _kern("softmax")
    fn = K.compile(k, "cuda", tune=False)
    assert isinstance(fn, lumen.Routed)
    ins = _inputs(k, 64, 1024, "float32")
    a = fn(**ins)
    b = fn(**ins)
    assert torch.equal(a, b) and fn.lumen_launches == 2
    # a kernel Lumen does not cover compiles to the plain Triton kernel
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    t = K.compile(K.kernel("t", [K.output("y", (i, j), K.tanh(x[i, j]))]), "cuda", tune=False)
    assert not isinstance(t, lumen.Routed)


def test_strided_lane_axis_stays_on_triton(monkeypatch):
    """A lane axis with a stride other than 1 (a transposed view): Triton orders its layout by
    contiguity, another tree; E1 refuses (TS1600) and the routed kernel runs Triton."""
    k = _kern("softmax")
    x = torch.randn(1000, 64, device="cuda").t()
    with pytest.raises(lumen.Unsupported, match="TS1600"):
        lumen.compile(k)(x=x)
    monkeypatch.setenv("TRUESTAR_LUMEN", "1")
    fn = K.compile(k, "cuda", tune=False)
    with pytest.warns(UserWarning, match="TS1610"):
        out = fn(x=x)
    assert torch.equal(out, _triton(k, {"x": x})) and fn.lumen_launches == 0
