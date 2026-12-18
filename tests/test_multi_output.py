"""Kernels with several outputs, end to end (docs/COMPILER.md, Kernels with several outputs).

Kernel layer: the generated tile program stores nothing before it has loaded everything, so
``call_into`` may write several outputs over several inputs; each output is checked against float64
with its own bound; the cache key separates kernels that differ in any output.

Compiler: a stored elementwise value read by the next stored elementwise value joins its kernel
(``Lowering._output_groups``), so an optimizer update is one kernel per parameter that writes the
param and its slots. The fused step gives the same bits as one kernel per value, is verified against
float64 output by output, keeps donated state in its buffers, replays from a CUDA graph and is
planned byte for byte by the memory planner.
"""

from __future__ import annotations

import copy
import os
import tempfile

import numpy as np
import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar import kernel as K  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import ProgramMismatchError, compile_program, lower  # noqa: E402
from truestar.compiler import memory as M  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402
from truestar.kernel import compiler as kcompiler  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402
from truestar.kernel import verify as kverify  # noqa: E402


@pytest.fixture(autouse=True)
def _one_update_kernel_per_param(monkeypatch):
    """These tests count one update kernel per param: updates of params of one shape, which
    Lowering._update_bundles joins into one kernel, stay apart here (tests/test_update_bundles.py
    covers the bundles and their bits)."""
    if "TRUESTAR_FUSE_SKIP" not in os.environ:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "updbundles")
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


CUDA = _has_gpu()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")


def _bits(t: torch.Tensor) -> bytes:
    # as bytes: numpy has no bfloat16 (a step's carried 16 bit weight copies, on by default)
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


@pytest.fixture(autouse=True)
def _pointwise_groups_only(monkeypatch):
    """These tests count the kernels and the outputs of the pointwise groups (``_output_groups``).
    Since 2026-11-28 an update kernel may also store its gradient's row sums and row flags
    (``_row_groups``, tests/test_view_fusion.py); that is off here so the counts stay about the
    groups this file is about."""
    monkeypatch.setattr("truestar.compiler.lower.ROW_OUTPUTS", "0")


# ----------------------------------------------------------------------------- the kernel layer


def _update_kernel(n=(48, 40)):
    """A momentum update as one kernel: m2 = m + (g - m) * 0.1, p2 = p - m2 * 0.5."""
    m, g, p = (K.Buffer(x, n, "float32") for x in ("m", "g", "p"))
    i, j = K.axis("i", n[0]), K.axis("j", n[1])
    m2 = m[i, j] + (g[i, j] - m[i, j]) * 0.1
    return K.kernel("update", [K.output("m2", (i, j), m2), K.output("p2", (i, j), p[i, j] - m2 * 0.5)])


def _stores_and_loads(src: str):
    lines = [ln.strip() for ln in src.splitlines()]
    loads = [k for k, ln in enumerate(lines) if "tl.load(" in ln]
    stores = [k for k, ln in enumerate(lines) if ln.startswith("tl.store(p_o")]
    return loads, stores


def test_tile_program_stores_nothing_before_its_last_load():
    """p2 reads p, which no expression before it loaded: with stores emitted output by output the
    load of p came after the store of m2, so m2 written over p (or over a buffer p2 still reads)
    would have been read back. Every load now precedes every store, also in the looped and the
    row reduction forms."""
    ck, _, _ = kir.canonicalize(_update_kernel())
    src, plan = tb.generate(ck, {})
    assert plan.kind == "tile"
    loads, stores = _stores_and_loads(src)
    assert len(stores) == 2 and len(loads) == 3
    assert max(loads) < min(stores), src
    # a row reduction kernel with two outputs: the same order in both of its forms
    x = K.Buffer("x", (8, 64), "float32")
    y = K.Buffer("y", (8, 64), "float32")
    a, b, c = K.axis("a", 8), K.axis("b", 64), K.axis("c", 64)
    red = K.kernel("red", [K.output("u", (a, b), x[a, b] - K.reduce_max(c, x[a, c])),
                           K.output("w", (a, b), y[a, b] * K.reduce_sum(c, x[a, c]))])
    rsrc, _ = tb.generate(kir.canonicalize(red)[0], {})
    forms = 0
    for part in rsrc.split("@triton.jit")[1:]:
        lines = [ln.strip() for ln in part.splitlines()]
        st = [k for k, ln in enumerate(lines) if ln.startswith("tl.store(p_o")]
        ld = [k for k, ln in enumerate(lines) if "tl.load(" in ln]
        if not st:
            continue                 # a helper function, not a kernel
        forms += 1
        assert len(st) == 2 and max(ld) < min(st), part
    assert forms == 2                # the one pass and the looped row reduction


def test_one_output_kernels_keep_their_source_and_key():
    """The rule changes nothing for a kernel with one output: its key carries no marker."""
    x = K.Buffer("x", (8, 16), "float32")
    i, j = K.axis("i", 8), K.axis("j", 16)
    one = kir.canonicalize(K.kernel("one", [K.output("o", (i, j), K.tanh(x[i, j]) * 2.0)]))[0]
    two = kir.canonicalize(_update_kernel())[0]
    assert "multi_output" not in kcompiler._key_text(one, "triton", {})
    assert f"multi_output=v{kcompiler.MULTI_OUTPUT_VERSION}" in kcompiler._key_text(two, "triton", {})
    assert "multi_output" not in kcompiler._key_text(two, "numba", {})   # the CPU loops did not change


def test_cache_key_covers_every_output():
    """Two kernels that differ only in their second output, or only in its dtype, never share a key."""
    def build(scale, dt="float32"):
        m, g = K.Buffer("m", (8, 8), "float32"), K.Buffer("g", (8, 8), "float32")
        i, j = K.axis("i", 8), K.axis("j", 8)
        return K.kernel("k", [K.output("a", (i, j), m[i, j] + g[i, j]),
                              K.output("b", (i, j), m[i, j] * scale, dt)])
    keys = {kcompiler.kernel_key(build(0.5), "cuda"), kcompiler.kernel_key(build(0.25), "cuda"),
            kcompiler.kernel_key(build(0.5, "float16"), "cuda")}
    assert len(keys) == 3
    assert kcompiler.kernel_key(build(0.5), "cuda") == kcompiler.kernel_key(build(0.5), "cuda")


def _sum_and_scale():
    x = K.Buffer("x", (4, 4096), "float32")
    i, j, c = K.axis("i", 4), K.axis("j", 4096), K.axis("c", 4096)
    return K.kernel("two", [K.output("total", (i, j), x[i, j] * 0.0 + K.reduce_sum(c, x[i, c])),
                            K.output("scaled", (i, j), x[i, j] * 3.0)])


def test_each_output_has_its_own_tolerance_and_floor():
    k = _sum_and_scale()
    whole = kverify.tolerance(k)
    own = kverify.output_tolerances(k)
    assert own["total"] == whole == kverify.BASE_TOL["float32"] * 3.0      # log2(4096) / 4
    assert own["scaled"] == kverify.BASE_TOL["float32"]                     # its own kernel sums nothing
    subs = kverify.output_kernels(k)
    assert kverify.element_floor(subs["scaled"]) == kverify.FLOOR_ELEMENTWISE
    assert kverify.element_floor(subs["total"]) == kverify.FLOOR_REDUCE
    one = K.kernel("one", [k.outputs[1]])
    assert kverify.output_kernels(one) == {"scaled": one} and kverify.output_tolerances(one) == {"scaled": 2e-5}
    # a 16 bit sibling does not widen a float32 output's bound either
    x = K.Buffer("x", (8, 8), "float32")
    i, j = K.axis("i", 8), K.axis("j", 8)
    mixed = K.kernel("mixed", [K.output("half", (i, j), x[i, j] * 2.0, "float16"),
                               K.output("full", (i, j), x[i, j] * 3.0, "float32")])
    assert kverify.output_tolerances(mixed) == {"half": kverify.BASE_TOL["float16"], "full": kverify.BASE_TOL["float32"]}


def test_an_error_under_the_siblings_bound_but_over_its_own_is_refused():
    """The elementwise output is wrong by 4e-5 relative: inside the sum's bound (6e-5), which was the
    whole kernel's bound for every output before, outside its own (2e-5)."""
    k = _sum_and_scale()
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 4096))
    refs = {"total": np.broadcast_to(x.sum(1, keepdims=True), x.shape).copy(), "scaled": x * 3.0}
    good = {n: v.copy() for n, v in refs.items()}
    kverify.check_outputs(k, "test", good, refs, kverify.output_tolerances(k))
    bad = {"total": refs["total"].copy(), "scaled": refs["scaled"] * (1.0 + 4e-5)}
    with pytest.raises(kverify.KernelMismatchError, match="output scaled"):
        kverify.check_outputs(k, "test", bad, refs, kverify.output_tolerances(k))
    # the same error on the sum is inside the sum's own bound
    ok = {"total": refs["total"] * (1.0 + 4e-5), "scaled": refs["scaled"].copy()}
    os.environ["TRUESTAR_VERIFY_BIAS"] = "off"       # a uniform scale leans by construction
    try:
        kverify.check_outputs(k, "test", ok, refs, kverify.output_tolerances(k))
        with pytest.raises(kverify.KernelMismatchError, match="output scaled"):
            kverify.check_outputs(k, "test", bad, refs, kverify.output_tolerances(k))
    finally:
        del os.environ["TRUESTAR_VERIFY_BIAS"]


def test_elementwise_inputs_multi_names_what_each_output_may_take():
    class Fake:
        def __init__(self, k):
            self.kernel = k
    k = _update_kernel()                      # inputs in order of first appearance: m, g, p
    assert [b.name for b in k.inputs] == ["m", "g", "p"]
    # m2 reads m and g; p2 reads p first and then, through m2, m and g
    assert M.elementwise_inputs_multi(Fake(k)) == [[0, 1], [2, 0, 1]]    # each in its own first load order
    assert M.elementwise_inputs(Fake(k)) == []          # the one output rule never takes such a kernel
    # a shifted read of g by either output makes g unsafe for both; m and p stay safe
    n = (48, 40)
    m, g, p = (K.Buffer(x, n, "float32") for x in ("m", "g", "p"))
    i, j = K.axis("i", n[0]), K.axis("j", n[1])
    shifted = K.kernel("s", [K.output("m2", (i, j), m[i, j] + g[i, j]),
                             K.output("p2", (i, j), p[i, j] - g[i, 0])])
    assert M.elementwise_inputs_multi(Fake(shifted)) == [[0], [2]]
    # another dtype is never taken, a reduction anywhere takes everything off the table
    half = K.kernel("h", [K.output("m2", (i, j), m[i, j] + g[i, j], "float16"),
                          K.output("p2", (i, j), p[i, j] - g[i, j])])
    assert M.elementwise_inputs_multi(Fake(half)) == [[], [2, 1]]
    c = K.axis("c", n[1])
    red = K.kernel("r", [K.output("m2", (i, j), m[i, j] + g[i, j]),
                         K.output("p2", (i, j), p[i, j] - K.reduce_sum(c, g[i, c]))])
    assert M.elementwise_inputs_multi(Fake(red)) == [[], []]


@gpu
def test_call_into_writes_several_outputs_over_their_inputs(monkeypatch):
    """Both outputs written over inputs the other output reads: the same bits as into new buffers,
    with the kernel's float64 check on (it reads the inputs as they were before the launch)."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    ck = K.compile(_update_kernel(), "cuda")
    g0 = torch.Generator().manual_seed(0)
    m, g, p = (torch.randn(48, 40, generator=g0).cuda() for _ in range(3))
    want = ck(m, g, p)
    assert set(want) == {"m2", "p2"}
    ref_m = m.double() + (g.double() - m.double()) * 0.1
    assert torch.allclose(want["m2"].double(), ref_m, rtol=1e-6, atol=1e-7)
    assert torch.allclose(want["p2"].double(), p.double() - ref_m * 0.5, rtol=1e-6, atol=1e-6)
    for targets in ("mp", "pm", "m-", "-g", "gm"):       # every pairing, also crossed and partial
        ins = {"m": m.clone(), "g": g.clone(), "p": p.clone()}
        tg = [None if c == "-" else ins[c] for c in targets]
        got = ck.call_into(tg, ins["m"], ins["g"], ins["p"])
        for t, name in zip(tg, ("m2", "p2")):
            if t is not None:
                assert got[name].data_ptr() == t.data_ptr(), targets
            assert _bits(got[name]) == _bits(want[name]), (targets, name)
    one = m.clone()
    with pytest.raises(TypeError, match="one storage for two outputs"):
        ck.call_into([one, one], m, g, p)
    with pytest.raises(TypeError, match="one target per output"):
        ck.call_into(m.clone(), m, g, p)


# ----------------------------------------------------------------------------- lowering


def _momentum_program(reader_between: bool = False, shape=("B", 24)):
    """m2 = m + g * g; p2 = p - m2 * g. With ``reader_between`` a third output sums m2 before p2."""
    b = Builder("momentum")
    p, m, g = (b.input(n, torch.float32, shape) for n in ("p", "m", "g"))
    m2 = b.op("add", m, b.op("mul", g, g))
    outs = [m2]
    if reader_between:
        outs.append(b.op("sum", m2, dims=[1], keepdim=False))
    p2 = b.op("sub", p, b.op("mul", m2, g))
    return b.build(outs + [p2])


def _inputs(n=16, w=24, device="cpu", seed=0):
    g0 = torch.Generator().manual_seed(seed)
    return [torch.randn(n, w, generator=g0).to(device) for _ in range(3)]


def _multi_steps(cp):
    return [s for _, s in cp.plan.all_steps() if isinstance(s, R.MultiKernelStep)]


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_a_stored_value_joins_the_kernel_of_its_reader(device, monkeypatch):
    """One kernel writes m2 and p2 (on the CPU backend only when asked: lower.MULTI_OUTPUT "all");
    the results are the float64 reference's within float32 and every call's checks pass."""
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "all")
    prog = _momentum_program()
    cp = compile_program(prog, device, "float32", verify="all")
    steps = _multi_steps(cp)
    assert len(steps) == 1 and cp.num_kernels == 1
    st = steps[0]
    assert len(st.outs) == 2 and st.out == st.outs[-1] and [n.op for n in st.nodes] == ["mul", "add", "mul", "sub"]
    assert [v.name for v, _, _ in st.check.outs] == [prog.outputs[0].name, prog.outputs[1].name]
    assert cp.report.kernels[0]["outputs"] == 2
    for seed in (0, 1):
        ins = _inputs(device=device, seed=seed)
        outs = cp([t.clone() for t in ins])
        want = ir.run(prog, *[t.cpu() for t in ins])
        for o, w in zip(outs, want):
            assert torch.allclose(o.double().cpu(), w.double(), rtol=2e-6, atol=1e-6)
    # off: one kernel per stored value, the same bits
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "0")
    off = compile_program(prog, device, "float32")
    assert _multi_steps(off) == [] and off.num_kernels == 2
    ins = _inputs(device=device, seed=2)
    assert [_bits(t) for t in cp([t.clone() for t in ins])] == [_bits(t) for t in off([t.clone() for t in ins])]


def test_the_cpu_default_fuses_only_with_its_loop_nests_on(monkeypatch):
    """On the CPU the group is one loop nest (cpu_backend.emit_fused), formed by default; with
    cpu_backend.TILE off or compiled in checks each value keeps its own kernel, as before."""
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "1")
    cp = compile_program(_momentum_program(), "cpu", "float32")
    assert len(_multi_steps(cp)) == 1 and cp.num_kernels == 1
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", False)
    cp = compile_program(_momentum_program(), "cpu", "float32")
    assert _multi_steps(cp) == [] and cp.num_kernels == 2
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    cp = compile_program(_momentum_program(), "cpu", "float32", sentinels="nan")
    assert _multi_steps(cp) == [] and cp.num_kernels == 2


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_a_value_something_else_reads_first_keeps_its_own_kernel(device, monkeypatch):
    """A sum reads m2 before p2 is computed: delaying m2 to p2's kernel would starve the sum, so
    nothing is joined."""
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "all")
    prog = _momentum_program(reader_between=True)
    cp = compile_program(prog, device, "float32")
    assert _multi_steps(cp) == [] and cp.num_kernels == 3
    ins = _inputs(device=device)
    for o, w in zip(cp(list(ins)), ir.run(prog, *[t.cpu() for t in ins])):
        assert torch.allclose(o.double().cpu(), w.double(), rtol=2e-6, atol=1e-5)


def _sibling_program(extra_inputs: int):
    """a = x + y (+ u + t), s = sum(w), b = x * y. The head b does not read a; they share x and y,
    and the sum runs between them."""
    bld = Builder("siblings")
    x, y, w = (bld.input(n, torch.float32, ("B", 24)) for n in ("x", "y", "w"))
    a = bld.op("add", x, y)
    for n in ("u", "t")[:extra_inputs]:
        a = bld.op("add", a, bld.input(n, torch.float32, ("B", 24)))
    s = bld.op("sum", w, dims=[1], keepdim=False)
    return bld.build([a, s, bld.op("mul", x, y)])


def test_outputs_that_share_an_input_join_across_other_steps_when_nothing_lingers(monkeypatch):
    """Not adjacent (a sum runs in between), so the lifetime rule decides. Everything a reads, the
    head reads too: joined. With one more input only a reads, a's own delayed buffer covers it:
    joined. With two, more would be held while the sum runs: a keeps its kernel."""
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "all")
    g0 = torch.Generator().manual_seed(3)
    for extra, fused in ((0, True), (1, True), (2, False)):
        prog = _sibling_program(extra)
        cp = compile_program(prog, "cpu", "float32")
        steps = _multi_steps(cp)
        assert (len(steps) == 1) == fused, extra
        assert cp.num_kernels == (2 if fused else 3)
        if fused:
            assert [n.op for n in steps[0].nodes][-1] == "mul" and len(steps[0].outs) == 2
            names = [s.name for s in cp.plan.steps if s.kind == "kernel"]
            assert names.index(steps[0].name) == 1          # at the head's place, after the sum
        ins = [torch.randn(5, 24, generator=g0) for _ in prog.inputs]
        for o, want in zip(cp(list(ins)), ir.run(prog, *ins)):
            assert torch.allclose(o.double(), want.double(), rtol=2e-6, atol=1e-5)


def test_a_16_bit_value_is_never_joined(monkeypatch):
    """A float16 value read back is rounded to 16 bits first; inside one kernel its reader would
    use the float32 number. Such values keep their kernels."""
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "all")
    cp = compile_program(_momentum_program(), "cpu", "float16")
    assert _multi_steps(cp) == [] and cp.num_kernels == 2


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_each_output_of_a_fused_step_is_checked_and_named(device, monkeypatch):
    """A lowering rule that is wrong for the second value only: the first output passes its check,
    the second is refused by name."""
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "all")
    real = lower.RULES["sub"]

    def bad_sub(L, node):
        lv = real(L, node)
        fn = lv.fn
        lv.fn = lambda idx, lo: fn(idx, lo) * 1.001
        return lv

    monkeypatch.setitem(lower.RULES, "sub", bad_sub)
    prog = _momentum_program()
    cp = compile_program(prog, device, "float32")
    assert len(_multi_steps(cp)) == 1
    with pytest.raises(ProgramMismatchError) as e:
        cp(_inputs(device=device))
    assert e.value.value == prog.outputs[1].name and e.value.op == "sub"


def test_region_check_uses_each_outputs_own_tolerance(monkeypatch):
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "all")
    cp = compile_program(_momentum_program(), "cpu", "float32")
    (st,) = _multi_steps(cp)
    assert set(st.check.tols) == {id(v) for v in cp.program.outputs}
    assert all(t == kverify.BASE_TOL["float32"] for t in st.check.tols.values())


def test_program_record_key_follows_the_switch(monkeypatch):
    from truestar import compile_cache
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "0")
    off = compile_cache._flags()
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "1")
    assert off["multi_output"] == "0" and compile_cache._flags()["multi_output"] is None


# ----------------------------------------------------------------------------- in place, update=, graphs


@gpu
def test_update_inputs_are_written_in_place_by_one_kernel():
    """update= binds p and m to their new values: both are written over the caller's tensors by the
    one launch, with the bits of a plain call, and a CUDA graph replays the same step."""
    prog = _momentum_program(shape=(64, 24))
    cp = compile_program(prog, "cuda", "float32", graphs="off")
    (st,) = _multi_steps(cp)
    picks = cp.plan.schedule.inplace_multi[cp.plan.steps.index(st)]

    taken = [st.spec.inputs[b].value.name for _, b, _, _ in picks]
    assert taken == ["m", "p"]                            # m2 over m, p2 over p: each its own old value
    p, m, g = _inputs(64, device="cuda")
    want = cp([p.clone(), m.clone(), g.clone()])
    p1, m1 = p.clone(), m.clone()
    out = cp([p1, m1, g], update={0: 1, 1: 0})
    assert out[1].data_ptr() == p1.data_ptr() and out[0].data_ptr() == m1.data_ptr()
    assert _bits(p1) == _bits(want[1]) and _bits(m1) == _bits(want[0])
    gp = cp.graphed(update={0: 1, 1: 0})
    p2, m2 = p.clone(), m.clone()
    for k in range(3):                                    # checked call and capture, then two replays
        gp([p2, m2, g])
        ref = cp([p.clone(), m.clone(), g]) if k == 0 else cp([ref[1], ref[0], g])
        assert _bits(p2) == _bits(ref[1]) and _bits(m2) == _bits(ref[0]), k
    assert gp.num_graphs == 1 and gp.replays >= 2


def _mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 10)).eval()


OPTS = {
    "sgd": (lambda: T.SGD(1e-2, momentum=0.9), 2),
    "nesterov": (lambda: T.SGD(1e-2, momentum=0.9, nesterov=True, weight_decay=0.05), 2),
    "adam": (lambda: T.Adam(1e-2, weight_decay=0.01), 3),
    "adamw": (lambda: T.AdamW(1e-2, weight_decay=0.01), 3),
}


def _step(opt, **kw):
    model = _mlp()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
    return T.build_train_step(prog, T.CrossEntropy(), OPTS[opt][0](), params=model, **kw)


def _batch(n=16, seed=1):
    g0 = torch.Generator().manual_seed(seed)
    return torch.randn(n, 32, generator=g0).cuda(), torch.randint(0, 10, (n,), generator=g0).cuda()


def _held_buffers(state):
    """{name: (address, weak reference to the storage)}: holds no reference, so the step's in place
    writes (memory.sole_owner counts references) are not changed by looking."""
    from truestar.train.compiled import _buffers
    return _buffers(state)


def _moved(state, before):
    """The carried values that are no longer the buffer they were. An address alone is not enough:
    a value written to a new tensor every step can be handed the block one of its earlier tensors
    freed by the caching allocator, and whether it is depends on the blocks earlier tests left cached
    (the nesterov case failed once that way after test_train_memory, 12-01)."""
    from truestar.train.compiled import _same_buffer
    return {n for n, t in state.items() if not _same_buffer(t, before[n])}


@gpu
def test_moved_is_not_fooled_by_a_reused_block():
    """Planted: a tensor freed and a new one of the same size, handed the same cached block."""
    t = torch.empty(64, device="cuda")
    before = _held_buffers({"m": t})
    ptr = t.data_ptr()
    del t
    u = torch.empty(64, device="cuda")
    assert u.data_ptr() == ptr                  # the allocator handed back the same block
    assert _moved({"m": u}, before) == {"m"}


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_mixed_precision_update_is_one_kernel_per_param_with_the_same_bits(opt, dtype, monkeypatch):
    """A mixed precision step keeps master weights and optimizer state in float32 islands: their
    update is fused the same way, reading the 16 bit gradient. The float16 step's values each select
    between the old value and the candidate (the loss scaler's overflow skip) and do not read each
    other; they are joined through the gradient they share, across the other parameters' kernels
    that run in between. Same bits as one kernel per value, the same values kept in their buffers."""
    torch.backends.cuda.matmul.allow_tf32 = False
    slots = OPTS[opt][1]
    amp = T.AutocastPolicy.cuda(getattr(torch, dtype))
    # the update alone (a weight's update in its gradient product's epilogue writes the gradient as
    # well: test_wgrad_fused_update_keeps_the_bits_of_one_kernel_per_value below)
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_UPDATE", "0")
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "0")
    off = CompiledTrainStep(_step(opt, amp=amp), "cuda")
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "1")
    on = CompiledTrainStep(_step(opt, amp=amp), "cuda")
    multi = _multi_steps(on.cp)
    assert len(multi) == 6 and all(len(s.outs) == slots for s in multi) and _multi_steps(off.cp) == []
    assert all(t == torch.float32 for s in multi for t in s.out_dtypes)       # the float32 islands
    assert on.cp.num_kernels == off.cp.num_kernels - 6 * (slots - 1)
    for k in range(4):
        x, y = _batch(seed=k)
        a, b = off(x, y, lr=1e-3), on(x, y, lr=1e-3)
        assert [_bits(t) for t in a] == [_bits(t) for t in b], k
    sa, sb = off.carried_state(), on.carried_state()
    for n in sa:
        assert _bits(sa[n]) == _bits(sb[n]), n
    assert on._aliased == off._aliased
    # donated (how a training step runs): every new value takes its old buffer, nothing more is held
    assert on.cp.memory_plan({"B": 16}, donate=True).peak_bytes <= \
        off.cp.memory_plan({"B": 16}, donate=True).peak_bytes
    # kept: one launch allocates all its outputs before the 16 bit gradient it read is released, so
    # the peak may grow by at most the largest gradient (64 x 64 elements of 2 bytes)
    grow = on.cp.memory_plan({"B": 16}).peak_bytes - off.cp.memory_plan({"B": 16}).peak_bytes
    assert grow <= 64 * 64 * 2, grow


@gpu
@pytest.mark.parametrize("opt", sorted(OPTS))
def test_optimizer_update_is_one_kernel_per_param_with_the_same_bits(opt, monkeypatch):
    """Every parameter's update is one launch that writes the param and its slots; four steps give
    the bits of the step with one kernel per value, state and loss; every carried tensor of the
    update keeps its buffer."""
    torch.backends.cuda.matmul.allow_tf32 = False
    slots = OPTS[opt][1]
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_UPDATE", "0")   # the update alone (see the test below)
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "0")
    off = CompiledTrainStep(_step(opt), "cuda", "float32")
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "1")
    on = CompiledTrainStep(_step(opt), "cuda", "float32")
    multi = _multi_steps(on.cp)
    assert len(multi) == 6 and all(len(s.outs) == slots for s in multi)      # 3 weights, 3 biases
    assert _multi_steps(off.cp) == []
    # an L2 decayed gradient (g + wd p), stored before because the slots each read it, is now inside
    l2 = 6 if opt in ("adam", "nesterov") else 0
    assert on.cp.num_kernels == off.cp.num_kernels - 6 * (slots - 1) - l2
    first = None
    for k in range(4):
        x, y = _batch(seed=k)
        a, b = off(x, y, lr=1e-2), on(x, y, lr=1e-2)
        assert [_bits(t) for t in a] == [_bits(t) for t in b], k
        if k == 0:
            first = _held_buffers(on.carried_state())
    sa, sb = off.carried_state(), on.carried_state()
    assert set(sa) == set(sb)
    for n in sa:
        assert _bits(sa[n]) == _bits(sb[n]), n
    # every carried value the step with one kernel per value writes over its own buffer still is
    # (the last bias slot and the 0 dim step count are not, in both), and the weights all are
    assert on._aliased == off._aliased
    assert _moved(sb, first) == set(sb) - on._aliased
    assert {n for n in sb if n.endswith("weight") or ".weight." in n} <= on._aliased
    # the donated plan (how the step runs) needs no more than with one kernel per value
    assert on.cp.memory_plan({"B": 16}, donate=True).peak_bytes <= \
        off.cp.memory_plan({"B": 16}, donate=True).peak_bytes


@gpu
@pytest.mark.parametrize("opt", sorted(OPTS))
@pytest.mark.parametrize("amp", [None, "bfloat16"])
def test_wgrad_fused_update_keeps_the_bits_of_one_kernel_per_value(opt, amp, monkeypatch):
    """With the default fused weight gradient update (trainstep2) a weight's update kernel also
    writes its gradient (the non finite check and the norm read it): one extra output on the
    product kernels only, and four steps keep the bits of the step with one kernel per value.
    The two tests above ran with it on since 2026-11-29 and failed on the output count."""
    torch.backends.cuda.matmul.allow_tf32 = False
    slots = OPTS[opt][1]
    # without weight copies (on by default for bfloat16 since 2026-12-08): the counts below are of
    # the update outputs; a copy is one more output of the same kernels (tests/test_wgrad_update.py)
    kw = {"amp": T.AutocastPolicy.cuda(torch.bfloat16), "weight_copies": False} if amp else {}
    dt = "float32" if amp is None else None
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "0")
    off = CompiledTrainStep(_step(opt, **kw), "cuda", *([dt] if dt else []))
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "1")
    on = CompiledTrainStep(_step(opt, **kw), "cuda", *([dt] if dt else []))
    multi = _multi_steps(on.cp)
    updates = [s for s in multi if s.name.endswith("_new")]       # one per parameter
    assert len(updates) == 6
    prod = [s for s in updates if any(n.op in ("matmul", "linear") for n in s.nodes)]
    assert all(len(s.outs) == slots + 1 for s in prod), [len(s.outs) for s in prod]
    assert all(len(s.outs) == slots for s in updates if s not in prod), [len(s.outs) for s in updates]
    for k in range(4):
        x, y = _batch(seed=k)
        a, b = off(x, y, lr=1e-2), on(x, y, lr=1e-2)
        assert [_bits(t) for t in a] == [_bits(t) for t in b], k
    sa, sb = off.carried_state(), on.carried_state()
    for n in sa:
        assert _bits(sa[n]) == _bits(sb[n]), n


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_fused_update_passes_every_check_on_every_call(opt):
    """verify='all': the kernel layer's check and the region check of every output run on each of
    three steps, in place writes included, and the end to end check passes."""
    torch.backends.cuda.matmul.allow_tf32 = False
    cs = CompiledTrainStep(_step(opt), "cuda", "float32", verify="all")
    assert len(_multi_steps(cs.cp)) == 6
    for k in range(3):
        x, y = _batch(seed=k)
        loss = cs(x, y, lr=1e-2)[0]
        assert torch.isfinite(loss)
    assert 0.0 < cs.cp.max_region_error < 2e-5 * 3     # under the longest reduction's bound, never zero


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_fused_update_replays_from_a_cuda_graph_bit_for_bit(opt, monkeypatch):
    torch.backends.cuda.matmul.allow_tf32 = False
    plain = CompiledTrainStep(_step(opt), "cuda", "float32")
    graph = CompiledTrainStep(_step(opt), "cuda", "float32", graph=True, warmup=2)
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "0")
    unfused = CompiledTrainStep(_step(opt), "cuda", "float32", graph=True, warmup=2)
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "1")
    assert len(_multi_steps(graph.cp)) == 6 and _multi_steps(unfused.cp) == []
    for k in range(6):
        x, y = _batch(seed=k)
        a, b, c = plain(x, y, lr=1e-2), graph(x, y, lr=1e-2), unfused(x, y, lr=1e-2)
        assert [_bits(t) for t in a] == [_bits(t) for t in b] == [_bits(t) for t in c], k
    assert graph._g is not None
    # the graph copies back what the graph of the unfused step copies back, nothing more
    assert graph.copied_back == unfused.copied_back and len(graph.copied_back) <= 2
    for n, t in plain.carried_state().items():
        assert _bits(t) == _bits(graph.carried_state()[n]), n


@gpu
def test_param_group_update_is_one_kernel_for_all_slots():
    """param_group=True: one flat buffer per carried value, and now one kernel for the whole update."""
    torch.backends.cuda.matmul.allow_tf32 = False
    cs = CompiledTrainStep(_step("adamw", param_group=True), "cuda", "float32")
    (st,) = _multi_steps(cs.cp)
    assert len(st.outs) == 3
    for k in range(3):
        x, y = _batch(seed=k)
        assert torch.isfinite(cs(x, y, lr=1e-2)[0])


def _measure(fn):
    torch.cuda.synchronize()
    req0 = torch.cuda.memory_stats().get("requested_bytes.all.current", 0)
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    return torch.cuda.memory_stats().get("requested_bytes.all.peak", 0) - req0, out


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_memory_plan_is_exact_for_a_fused_update(opt, monkeypatch):
    """The planner's bytes equal the allocator's for the step with fused updates, kept and donated,
    and the number of in place launches equals the plan's."""
    from truestar.ir.core import eval_dim, symbol
    torch.backends.cuda.matmul.allow_tf32 = False
    step = _step(opt)
    cp = compile_program(step.program, "cuda", "float32", graphs="off")
    assert len(_multi_steps(cp)) == 6
    g0 = torch.Generator().manual_seed(1)
    base = []
    for v in step.program.inputs:
        if v.name in step.initial:
            t = step.initial[v.name].clone()
        elif v.name == "lr":
            t = torch.tensor(1e-2, dtype=torch.float64)
        elif v.type.dtype.is_floating_point:
            t = torch.randn(tuple(eval_dim(d, {symbol("B"): 32}) for d in v.type.shape), generator=g0)
        else:
            t = torch.randint(0, 10, tuple(eval_dim(d, {symbol("B"): 32}) for d in v.type.shape), generator=g0)
        base.append(t.to("cuda", torch.float32) if t.dtype.is_floating_point else t.cuda())
    ref = cp([t.clone() for t in base])
    cp([t.clone() for t in base])
    kept = [t.clone() for t in base]
    req, out = _measure(lambda: cp(kept))
    assert req == cp.memory_plan({"B": 32}, rounding=False).peak_bytes
    calls = []
    real = R.KernelStep.run_into
    monkeypatch.setattr(R.KernelStep, "run_into", lambda self, env, rt, j: (calls.append(self.name),
                                                                         real(self, env, rt, j))[1])
    ins = [t.clone() for t in base]
    torch.cuda.synchronize()
    req, out = _measure(lambda: cp(ins, donate=True))
    don = cp.memory_plan({"B": 32}, donate=True, rounding=False)
    assert req == don.peak_bytes
    assert len(calls) == cp.memory_plan({"B": 32}, donate=True).inplace_steps
    assert sum(1 for c in calls if c.endswith("_new")) == 6          # each fused update, once
    assert [_bits(a) for a in out] == [_bits(b) for b in ref]
