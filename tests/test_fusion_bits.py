"""A fused value has the bits of the stored value (docs/KERNEL_IR.md, section 4b).

The fusion pass decides per program which values become buffers: a scalar with one reader is inlined
into its reader's kernel, the same scalar with two readers is stored. Two programs that share a
subgraph (a replica that owns one tensor and the single device step, a pipeline stage and the whole
model) must give that subgraph the same float32 bits, so inlining may not change a bit. On the numba
CPU backend it did: a float32 load times a Python float literal is a float64 there, so an inlined
value stayed a float64 register value and was never rounded where the store would have rounded it.

Each test compiles a program twice, once with the value under test inlined and once with it stored
(it is returned as an extra output), and compares the bits.
"""

import os
import sys

import pytest
import torch

from truestar import ir
from truestar import kernel as K
from truestar.compiler import CompiledExecutor, compile_program

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])
F32, F64 = torch.float32, torch.float64


def _const(b, v, dtype=F64):
    return b.param("c", torch.tensor(v, dtype=dtype))


def _update_program(store):
    """One optimizer style update of a float32 tensor: a float64 scalar chain from the step inputs (the
    decay and the step size), a float32 clipping factor from a float32 norm, all read once."""
    b = ir.Builder("update_stored" if store else "update_fused")
    p = b.input("p", F32, (32, 8))
    g = b.input("g", F32, (32, 8))
    norm = b.input("norm", F32, ())
    lr = b.input("lr", F64, ())
    t = b.input("t", F64, ())
    decay = b.op("sub", _const(b, 1.0), b.op("mul", lr, _const(b, 0.01)))
    c1 = b.op("neg", b.op("expm1", b.op("mul", t, _const(b, -0.10536051565782628))))
    step = b.op("div", lr, c1)
    coef = b.op("clamp", b.op("div", _const(b, 0.05, F32), b.op("add", norm, _const(b, 1e-6, F32))), max=1.0)
    gc = b.op("mul", g, b.op("cast", coef, dtype=F32))
    q = b.op("sub", b.op("mul", p, b.op("cast", decay, dtype=F32)), b.op("mul", gc, b.op("cast", step, dtype=F32)))
    return b.build([q] + ([decay, step, coef] if store else []))


def _update_inputs():
    g = torch.Generator().manual_seed(0)
    return [torch.randn(32, 8, generator=g) * 0.1, torch.randn(32, 8, generator=g) * 0.1,
            torch.tensor(1.9379588, dtype=F32), torch.tensor(1e-2, dtype=F64), torch.tensor(3.0, dtype=F64)]


@pytest.mark.parametrize("device", DEVICES)
def test_scalar_chain_read_once_has_the_bits_of_the_stored_scalars(device):
    ins = _update_inputs()
    fused = compile_program(_update_program(False), device, "float32")(list(ins))[0].cpu()
    stored = compile_program(_update_program(True), device, "float32")(list(ins))[0].cpu()
    assert fused.dtype == F32
    assert torch.equal(fused, stored), int((fused != stored).sum())


def _mlp_program(store):
    """linear -> gelu -> row sums -> an affine map of the sums. The pre activation and the row sums
    have one reader each, so they are inlined unless they are returned."""
    b = ir.Builder("mlp_stored" if store else "mlp_fused")
    x = b.input("x", F32, ("B", 8))
    g = torch.Generator().manual_seed(1)
    w = b.param("w", torch.randn(16, 8, generator=g) * 0.3)
    bias = b.param("b", torch.randn(16, generator=g) * 0.3)
    h = b.op("linear", x, w, bias)
    a = b.op("gelu", h, approximate="none")
    s = b.op("sum", b.op("mul", a, _const(b, 0.3, F32)), dims=[1], keepdim=False)
    y = b.op("add", b.op("div", s, _const(b, 7.0, F32)), _const(b, 0.1, F32))
    return b.build([a, y] + ([h, s] if store else []))


@pytest.mark.parametrize("device", DEVICES)
def test_inlined_tensors_and_reductions_have_the_bits_of_the_stored_ones(device):
    x = torch.randn(12, 8, generator=torch.Generator().manual_seed(2))
    fused = [o.cpu() for o in compile_program(_mlp_program(False), device, "float32", deterministic=True)([x])]
    stored = [o.cpu() for o in compile_program(_mlp_program(True), device, "float32", deterministic=True)([x])]
    for name, a, c in zip(("gelu", "affine of the row sums"), fused, stored):
        assert torch.equal(a, c), (name, int((a != c).sum()))


def test_round32_rounds_in_the_cpu_kernel_and_is_the_identity_in_the_float64_reference():
    """The kernel IR op behind it: round32(x) is x rounded to float32 in a numba kernel, x itself in the
    float64 reference (so verification still compares with the unrounded float64 result)."""
    import numpy as np
    from truestar.kernel import reference

    i = K.axis("i", 64)
    x = K.buffer("x", (64,))[i]
    inner = x * 0.1 + 0.7
    one = K.kernel("fused", [K.output("y", (i,), K.ir.round32(inner) * 3.3)])
    plain = K.kernel("plain", [K.output("y", (i,), inner * 3.3)])
    first = K.kernel("first", [K.output("y", (i,), inner)])
    second = K.kernel("second", [K.output("y", (i,), x * 3.3)])
    data = torch.randn(64, generator=torch.Generator().manual_seed(4))
    got = K.compile(one, "cpu")(x=data)
    two = K.compile(second, "cpu")(x=K.compile(first, "cpu")(x=data))
    assert torch.equal(got, two)                                   # the bits of store then load
    unrounded = K.compile(plain, "cpu")(x=data)
    assert not torch.equal(unrounded, two)                         # which the float64 register did not have
    ref = reference.run_reference(one, {"x": data.numpy().astype(np.float64)})["y"]
    want = reference.run_reference(plain, {"x": data.numpy().astype(np.float64)})["y"]
    assert np.array_equal(ref, want)


def _step_values(step, seed=0):
    g = torch.Generator().manual_seed(seed)
    vals = {}
    for v in step.program.inputs:
        sh = tuple(v.type.shape)
        if v.name == "lr":
            vals[v.name] = torch.tensor(1e-2, dtype=F64)
        elif v.name == "t":
            vals[v.name] = torch.tensor(1.0, dtype=F64)
        elif v.name.startswith("opt_v"):
            vals[v.name] = torch.rand(sh, generator=g) * 1e-3
        else:
            vals[v.name] = torch.randn(sh, generator=g, dtype=v.type.dtype) * 0.1
    return vals


@pytest.mark.parametrize("rank,world", [(0, 2), (1, 4), (2, 4)])
def test_update_of_one_owned_tensor_is_bitwise_the_single_device_update(rank, world):
    """The sharded update program of a replica that owns one tensor (its optimizer scalars and the
    clipping factor have one reader there) against the single device program (four readers), on the
    compiled CPU executor, with no scalar returned to keep it stored."""
    import test_multigpu as T

    truestar, optim, net, loss, _ = T._native()

    class Comm:
        pass

    Comm.rank, Comm.world = rank, world
    full = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=0.05, executor="cpu", accumulate=2)
    part = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=0.05, executor="cpu", data_parallel=Comm(),
                               shard=1, shard_gradients=False)
    own, n = part._own, full._n_params
    assert len(own) == 1
    # only the carried values and the three results: no scalar kept stored by being an output
    assert len(part.program.outputs) == 3 + 3 * len(own), [o.name for o in part.program.outputs]
    vals = _step_values(full)
    fo = full._run([vals[v.name] for v in full.program.inputs])
    po = part._run([vals[v.name] for v in part.program.inputs])
    for j, what in enumerate(("param", "m", "v")):
        a, c = fo[3 + n * j + own[0]], po[3 + j]
        assert torch.equal(a, c), (what, int((a != c).sum()))


@pytest.mark.parametrize("world", [2, 3])
def test_stage_gradients_are_bitwise_the_whole_program_gradients(tmp_path, world):
    """Pipeline stages chained by hand on the compiled CPU executor: every stage's parameter gradients
    are the whole program's, bit for bit. A stage's forward program fuses what the whole backward
    program stores (the pre activation of a GELU), so this needs inlined values with stored bits."""
    import test_pipeline_step as T
    from truestar.train import ops as train_ops

    T._SRC_DIR = str(tmp_path)
    truestar, optim, whole, stages, init = T._model(world)
    ex = CompiledExecutor("cpu", dtype="float32", deterministic=True)
    x, y = T._data()[0]
    x, y = x[:12], y[:12]

    def leaves(t):
        return [t["w"], t["b"]] if "w" in t else [v for k in t for v in leaves(t[k])]

    Pw = whole.specialize().program
    pn = [v.name for v in Pw.inputs if v.name.startswith("p_")]
    Gw = train_ops.grad(Pw, pn, of=[0])
    vals = dict(zip(pn, [t for key, _ in stages for t in leaves(init[key])]))
    vals["x"], vals["y"] = x, y
    ow = ex.prepare(Gw)([vals[v.name] for v in Gw.inputs])
    h, progs = x, []
    for s, (key, fn) in enumerate(stages):
        P = fn.specialize().program
        names = [v.name for v in P.inputs]
        pnames = [n for n in names if n.startswith("p")]
        d = dict(zip(pnames, leaves(init[key])))
        d["x" if s == 0 else "h"] = x if s == 0 else h
        if s == world - 1:
            d["y"] = y
        progs.append((P, d, pnames))
        if s < world - 1:
            h = ex.prepare(P)([d[n] for n in names])[0]
    cot, grads = None, {}
    for s in reversed(range(world)):
        P, d, pnames = progs[s]
        G = train_ops.grad(P, pnames + ([] if s == 0 else ["h"]), of=[0])
        extra = [v.name for v in G.inputs if v.name not in d]
        if extra:
            d[extra[0]] = cot
        o = ex.prepare(G)([d[v.name] for v in G.inputs])
        nf = len(P.outputs)
        if s == world - 1:
            assert torch.equal(o[0], ow[0])
        grads[s] = o[nf:nf + len(pnames)]
        if s:
            cot = o[nf + len(pnames)]
    got = [g for s in range(world) for g in grads[s]]
    assert len(got) == len(pn)
    for name, a, c in zip(pn, got, ow[1:]):
        assert torch.equal(a, c), (name, int((a != c).sum()), float((a - c).abs().max()))
