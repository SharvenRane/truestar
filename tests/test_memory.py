"""Static memory planner, buffer reuse, donation and verified recomputation (docs/MEMORY.md).

GPU tests compare the plan (made before any launch) with torch's allocator statistics of a real
call: ``requested_bytes`` must equal the planned bytes exactly, ``max_memory_allocated`` may exceed
the 512 byte rounded plan only by cached blocks the allocator does not split (under 1 MiB each)."""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

from truestar import codes, ir
from truestar.compiler import memory as M

CUDA = torch.cuda.is_available() and torch.cuda.device_count() > 0
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def test_parse_and_format_bytes():
    assert M.parse_bytes("6 GiB") == 6 * 2 ** 30
    assert M.parse_bytes("512MB") == 512 * 10 ** 6
    assert M.parse_bytes("1.5k") == 1500
    assert M.parse_bytes(4096) == 4096
    with pytest.raises(ValueError):
        M.parse_bytes("lots")
    assert M.fmt_bytes(3 * 2 ** 20) == "3.00 MiB"
    assert M.block_bytes(1, "cuda") == 512 and M.block_bytes(513, "cuda") == 1024 and M.block_bytes(0, "cuda") == 0


def test_codes_registered():
    for c in ("TS420", "TS421"):
        assert c in codes.CODES
    assert M.MemoryBudgetError.code == "TS420"


# ----------------------------------------------------------------------------- models


class Attention(nn.Module):
    def __init__(self, d=64, h=4):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Residual(nn.Module):
    """An elementwise kernel reading a dead buffer: a candidate for writing over it."""

    def __init__(self, d=256):
        super().__init__()
        self.a = nn.Linear(d, d)
        self.b = nn.Linear(d, d)

    def forward(self, x):
        h = self.b(torch.relu(self.a(x)))
        g = h.t().reshape(-1)              # a copy (the transpose is not contiguous)
        return torch.tanh(g * 2.0 + 1.0)   # elementwise in the dead copy: written over it


def _models():
    torch.manual_seed(0)
    return {
        "mlp": (nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10),
                              nn.Softmax(-1)), (64,)),
        "transformer": (nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True), (16, 64)),
        "attention": (Attention(), (32, 64)),
        "residual": (Residual(), (256,)),
    }


def _prog(name, max_b=64):
    model, shape = _models()[name]
    model = model.eval()
    return model, shape, ir.import_module(copy.deepcopy(model), (torch.randn(2, *shape),),
                                          dynamic_shapes=({0: Dim("B", max=max_b)},))


def _measure(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    req0 = torch.cuda.memory_stats().get("requested_bytes.all.current", 0)
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    reqp = torch.cuda.memory_stats().get("requested_bytes.all.peak", 0) - req0
    return peak, reqp, out


# ----------------------------------------------------------------------------- plan vs measured


@gpu
@pytest.mark.parametrize("name", ["mlp", "transformer", "attention", "residual"])
@pytest.mark.parametrize("reuse", [True, False])
def test_planned_peak_equals_measured(name, reuse):
    from truestar.compiler import compile_program
    _, shape, prog = _prog(name)
    cp = compile_program(prog, "cuda", "float32", memory_reuse=reuse, graphs="off")  # measures the ordinary call's own allocations
    # one call at another batch size decides the library duels (their key ignores the batch), so the
    # plans below know each linear's side whatever the tune cache held before (a fresh
    # cache's first launch picked the side after the plan, which held the bound of both sides)
    cp([torch.randn(2, *shape, device="cuda")])
    for b in (1, 7, 33):
        x = torch.randn(b, *shape, device="cuda")
        planned = cp.memory_plan([x])                   # before any launch at this batch size; the
        requested = cp.memory_plan([x], rounding=False)  # tensors give the input's alignment
        assert planned.notes == []
        bound = cp.memory_plan({"B": b}, rounding=False)    # dims: input offsets unknown, a bound
        assert bound.peak_bytes >= requested.peak_bytes, (name, b, bound.peak_bytes, requested.peak_bytes)
        cp([x])
        cp([x])
        peak, req, _ = _measure(lambda: cp([x]))
        assert req == requested.peak_bytes, (name, b, req, requested.peak_bytes)
        assert planned.peak_bytes <= peak <= planned.peak_bytes + 2 ** 20, (name, b, peak, planned.peak_bytes)
        if not reuse:
            assert planned.peak_bytes == planned.hold_peak_bytes


@gpu
@pytest.mark.parametrize("side", [0, 1])
def test_plan_before_a_launch_follows_the_decided_duel(monkeypatch, tmp_path, side):
    """test_memory's attention plans depended on the tune cache. Its qkv and out linears are
    library slot steps whose side (Lumen or Triton) a timed duel decides at the first launch and the
    tune cache keeps; the Triton side holds the step's reservation, the library side only its call.
    Fails before with the library side (side 1): a plan made before a launch at a new batch size, by
    the same program or by a fresh compile reading the stored choice, held the reservation (58112
    planned vs 32768 measured at B 1). After: a decided duel gives its side to the plan; with the
    input tensors (alignment known) planned == measured for both sides, from a fresh cache dir."""
    from truestar.compiler import compile_program
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(KC.CompiledKernel, "_route_choice",
                        lambda self, got, L, form, canon, mats: ({"LIB": side}, {}))
    _, shape, prog = _prog("attention")
    first = compile_program(prog, "cuda", "float32", graphs="off")
    first([torch.randn(2, *shape, device="cuda")])         # decides the duels, stored in tmp_path
    fresh = compile_program(prog, "cuda", "float32", graphs="off")    # reads them from the cache
    for cp in (first, fresh):
        for b in (1, 7):
            x = torch.randn(b, *shape, device="cuda")
            requested = cp.memory_plan([x], rounding=False)          # before any launch at b
            cp([x])
            cp([x])
            _, req, _ = _measure(lambda: cp([x]))
            assert req == requested.peak_bytes, (side, cp is fresh, b, req, requested.peak_bytes)


@gpu
@pytest.mark.parametrize("name", ["mlp", "transformer", "attention", "residual"])
def test_reuse_gives_the_same_bits(name):
    from truestar.compiler import compile_program
    _, shape, prog = _prog(name)
    reuse = compile_program(prog, "cuda", "float32")
    hold = compile_program(prog, "cuda", "float32", memory_reuse=False)
    x = torch.randn(9, *shape, device="cuda")
    for _ in range(2):                    # the checked first call and a plain call
        a, b = reuse([x]), hold([x])
        assert all(torch.equal(p, q) for p, q in zip(a, b))
    mp = reuse.memory_plan([x])          # the input's alignment known: no copy bound on a library step
    assert mp.peak_bytes <= mp.hold_peak_bytes
    if name in ("transformer", "attention"):
        assert mp.peak_bytes < mp.hold_peak_bytes
    if name == "mlp":
        # since 2026-11-29 the plan counts the split K partials of the first contraction (cuBLAS off
        # by default): that step, before anything can be reused, is the peak of both plans; reuse
        # still lowers the live bytes of later steps
        hp = hold.memory_plan({"B": 9})
        assert any(r["live"] < h["live"] for r, h in zip(mp.timeline, hp.timeline))


@gpu
def test_in_place_reuse_is_planned_and_happens(monkeypatch):
    from truestar.compiler import compile_program, runtime as R
    _, shape, prog = _prog("residual")
    cp = compile_program(prog, "cuda", "float32", graphs="off")  # measures the ordinary call's own allocations
    mp = cp.memory_plan({"B": 64})
    assert mp.inplace_steps >= 1
    assert mp.peak_bytes <= mp.no_inplace_peak_bytes
    x = torch.randn(64, *shape, device="cuda")
    ref = compile_program(prog, "cuda", "float32", memory_reuse=False)([x])
    cp([x])
    calls = []
    real = R.KernelStep.run_into
    monkeypatch.setattr(R.KernelStep, "run_into", lambda self, env, rt, j: (calls.append(self.name),
                                                                             real(self, env, rt, j))[1])
    _, req, out = _measure(lambda: cp([x]))
    assert len(calls) == mp.inplace_steps
    assert req == cp.memory_plan({"B": 64}, rounding=False).peak_bytes
    assert all(torch.equal(a, b) for a, b in zip(out, ref))


class ResidualProjection(nn.Module):
    """``h + W2 relu(W1 h)``: the residual add lands in the output projection's epilogue, and h
    dies there, so the projection's output may take h's buffer."""

    def __init__(self, d=256, f=1024):
        super().__init__()
        self.pre = nn.Linear(d, d)
        self.up = nn.Linear(d, f)
        self.down = nn.Linear(f, d)

    def forward(self, x):
        h = self.pre(x)                         # an intermediate (a program input is never written over)
        return h + self.down(torch.relu(self.up(h)))


@gpu
@pytest.mark.parametrize("side", ["lumen", "triton", "deterministic"])
def test_projection_output_takes_the_residual_buffer(monkeypatch, side):
    """A contraction with a residual add epilogue writes its output over the residual when the
    residual dies there (memory._product_epilogue), on the library slot (Lumen's GEMM), on the
    Triton launch, and on a deterministic program (always Triton). Before: in place steps 0 and the
    output took a buffer of its own (TransformerEncoderLayer d256 B1: 768 KiB, eager's peak). After:
    the planned in place write happens, the measured requested peak is the plan's and is lower than
    without in place reuse, and the bits equal those of the program without reuse."""
    from truestar.compiler import compile_program, runtime as R
    from truestar.kernel import compiler as KC
    if side != "deterministic":
        lib = int(side == "lumen")
        monkeypatch.setattr(KC.CompiledKernel, "_route_choice",
                            lambda self, got, L, form, canon, mats: ({"LIB": lib}, {}))
    torch.manual_seed(0)
    model = ResidualProjection().eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 256),), dynamic_shapes=({0: Dim("B", max=8)},))
    det = side == "deterministic"
    cp = compile_program(prog, "cuda", "float32", deterministic=det, graphs="off")
    ref = compile_program(prog, "cuda", "float32", deterministic=det, memory_reuse=False, graphs="off")
    x = torch.randn(4, 16, 256, device="cuda")
    mp = cp.memory_plan([x])
    assert mp.inplace_steps >= 1
    assert mp.peak_bytes < mp.no_inplace_peak_bytes
    want = ref([x])[0].clone()
    assert torch.equal(cp([x])[0], want)          # the checked first call
    calls = []
    real = R.KernelStep.run_into
    monkeypatch.setattr(R.KernelStep, "run_into", lambda self, env, rt, j: (calls.append(self.name),
                                                                             real(self, env, rt, j))[1])
    _, req, out = _measure(lambda: cp([x]))
    assert len(calls) == mp.inplace_steps
    assert req == cp.memory_plan([x], rounding=False).peak_bytes
    assert torch.equal(out[0], want)


def test_product_epilogue_offers_the_residual_only():
    """The index rule still holds for a product: the residual (loaded at the output's index) is
    offered, the operands (loaded along K) and the bias (another shape) are not."""
    from truestar import kernel as K
    i, n, k = K.axis("i", 8), K.axis("n", 16), K.axis("k", 32)
    r = K.Buffer("r", (8, 16), "float32")
    a = K.Buffer("a", (8, 32), "float32")
    w = K.Buffer("w", (16, 32), "float32")
    b = K.Buffer("b", (16,), "float32")
    kern = K.kernel("proj", [K.output("o", (i, n), r[i, n] + (K.reduce_sum(k, a[i, k] * w[n, k]) + b[n]))])

    class _Art:
        backend = "triton"

        class plan:
            kind = "contraction"

    fake = _Fake(kern)
    fake.art = _Art()
    names = [buf.name for buf in kern.inputs]
    assert [names[j] for j in M.elementwise_inputs(fake)] == ["r"]
    fake2 = _Fake(kern)                 # no contraction plan: a reduction keeps every buffer its own
    assert M.elementwise_inputs(fake2) == []


def test_elementwise_inputs_rejects_reductions_and_shifted_reads():
    from truestar import kernel as K
    x = K.Buffer("x", (8, 16), "float32")
    i, j = K.axis("i", 8), K.axis("j", 16)
    good = K.kernel("ew", [K.output("o", (i, j), K.tanh(x[i, j]) * 2.0)])
    assert M.elementwise_inputs(_Fake(good)) == [0]
    jj = K.axis("jj", 16)
    red = K.kernel("red", [K.output("o", (i, j), x[i, j] - K.reduce_max(jj, x[i, jj]))])
    assert M.elementwise_inputs(_Fake(red)) == []
    xt = K.Buffer("xt", (16, 16), "float32")
    a, b = K.axis("a", 16), K.axis("b", 16)
    transposed = K.kernel("t", [K.output("o", (a, b), xt[b, a])])
    assert M.elementwise_inputs(_Fake(transposed)) == []


class _Fake:
    def __init__(self, k):
        self.kernel = k


# ----------------------------------------------------------------------------- budgets


@gpu
def test_budget_error_names_the_line_and_the_largest_batch_that_fits():
    from truestar.compiler import compile_program
    _, shape, prog = _prog("transformer", max_b=256)
    probe = compile_program(prog, "cuda", "float32")
    want = probe.memory_plan({"B": 100}).total_bytes
    with pytest.raises(M.MemoryBudgetError) as e:
        compile_program(prog, "cuda", "float32", memory_budget=want)     # planned at B=256, the declared max
    err = e.value
    assert "[TS420]" in str(err) and "Nothing was launched" in str(err)
    assert "peak at " in str(err) and ".py:" in str(err)                   # the source line at the peak
    fit = err.fits["B"]
    assert probe.memory_plan({"B": fit}).total_bytes <= want < probe.memory_plan({"B": fit + 1}).total_bytes
    assert fit >= 100
    cp = compile_program(prog, "cuda", "float32", memory_budget=want, memory_dims={"B": fit})
    cp([torch.randn(fit, *shape, device="cuda")])


@gpu
def test_unbounded_symbol_is_checked_before_the_first_launch():
    from truestar.compiler import compile_program
    b = ir.Builder("unbounded")
    x = b.input("x", torch.float32, ("B", 64))          # B has no upper bound
    y = b.op("tanh", b.op("linear", x, b.param("w", torch.randn(256, 64)), None))
    prog = b.build([y])
    shape = (64,)
    cp = compile_program(prog, "cuda", "float32", memory_budget="1 MiB")
    cp([torch.randn(4, *shape, device="cuda")])
    with pytest.raises(M.MemoryBudgetError):
        cp([torch.randn(4096, *shape, device="cuda")])
    launched = {s.ck.name: list(s.ck._fast) for _, s in cp.plan.all_steps() if s.kind == "kernel"}
    assert all(all(sig[0][0][0] == 4 for sig in sigs) for sigs in launched.values()), launched


def test_recompute_needs_a_budget():
    if not CUDA:
        pytest.skip("needs CUDA")
    from truestar.compiler import compile_program
    _, _, prog = _prog("mlp")
    with pytest.raises(ValueError):
        compile_program(prog, "cuda", "float32", recompute=True)


# ----------------------------------------------------------------------------- donation


def _adamw_step():
    from truestar import train as T
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(128, 512), nn.Tanh(), nn.Linear(512, 64)).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 128),), dynamic_shapes=({0: Dim("B", max=64)},))
    return T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9, weight_decay=0.1), params=model)


def _step_inputs(step, b=32):
    from truestar.ir.core import eval_dim, symbol
    g = torch.Generator().manual_seed(1)
    vals = []
    for v in step.program.inputs:
        if v.name in step.initial:
            t = step.initial[v.name].clone()
        elif v.name == "lr":
            t = torch.tensor(1e-3, dtype=torch.float64)
        else:
            t = torch.randn(tuple(eval_dim(d, {symbol("B"): b}) for d in v.type.shape), generator=g)
        # each in its working form: float32, lr and step included (float64 by convention only, no island)
        vals.append(t.to("cuda", torch.float32) if t.dtype.is_floating_point else t.cuda())
    return vals


@gpu
def test_donated_params_and_momentum_are_updated_in_place_with_the_same_bits():
    from truestar.compiler import compile_program
    step = _adamw_step()
    cp = compile_program(step.program, "cuda", "float32")
    base = _step_inputs(step)
    ref = cp([t.clone() for t in base])                                  # checked call, nothing donated
    kept = cp.memory_plan({"B": 32})
    don = cp.memory_plan({"B": 32}, donate=True)
    assert don.peak_bytes < kept.peak_bytes
    for _ in range(2):
        ins = [t.clone() for t in base]
        torch.cuda.synchronize()
        _, req, out = _measure(lambda: cp(ins, donate=True))
        assert ins == []                                                  # the executor took them
        assert all(torch.equal(a, b) for a, b in zip(out, ref))
    assert req == cp.memory_plan({"B": 32}, donate=True, rounding=False).peak_bytes


@gpu
def test_donation_never_writes_over_a_tensor_the_caller_still_holds():
    from truestar.compiler import compile_program
    step = _adamw_step()
    cp = compile_program(step.program, "cuda", "float32")
    base = _step_inputs(step)
    cp([t.clone() for t in base])
    held = [t.clone() for t in base]
    snapshot = [t.clone() for t in held]
    cp(list(held), donate=True)            # a copy of the list: the caller keeps every tensor
    assert all(torch.equal(a, b) for a, b in zip(held, snapshot))


# ----------------------------------------------------------------------------- recompute


class TinyLM(nn.Module):
    def __init__(self, d=64, layers=3, vocab=96):
        super().__init__()
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True)
                                     for _ in range(layers)])
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def _lm():
    from truestar import train as T
    torch.manual_seed(0)
    model = TinyLM().eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32, 64),), dynamic_shapes=({0: Dim("B", max=16)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    x = torch.randn(8, 32, 64, device="cuda")
    y = torch.randint(0, 96, (8, 32), device="cuda")
    params = [dict(model.named_parameters())[n].detach().cuda() for n in names]
    return gp, [x, y] + params


# 2026-11-30: 0.57 -> 0.62. Since the 0.2.1 merge (b8dad776) the step's peak without recompute went
# from 3.04 to 3.17 MiB (CPU plan: 3192320 -> 3324928 bytes) and the recompute plan's floor from 2.39
# to about 2.51 MiB on the PC (the peak at a linear's data gradient, values the recompute cannot drop),
# so 57% of the peak (2.48 MiB in all) fell under the floor (TS420 on integ-next 5be9cd9a). 60% asks
# the recompute plan for 60% of the step's peak on the PC (0.60 left 2.50 against 2.51 MiB), still a cut only recompute makes.
RECOMPUTE_SHARE = 0.62


@pytest.mark.slow
@gpu
def test_recompute_fits_the_budget_with_bitwise_equal_gradients():
    from truestar.compiler import compile_program
    gp, inputs = _lm()
    base = compile_program(gp, "cuda", "float32")
    ref = base(inputs)
    mp0 = base.memory_plan({"B": 8})
    # a share of the peak without recompute: since the relu gradient reads its output (2026-11-24)
    # 55%, and since the fused cross entropy forward (EW-12, a7f36fd) stores no log_softmax the peak
    # is 160 KiB lower again (3.18 against 3.34 MB), so 55% of it (2.449 MB in all) fell under the
    # attention gradient step's own floor (2.45 MB, TS420). 57% of the new peak (2.513 MB in all) is
    # still a tighter absolute budget than 55% of the old one (2.539 MB) asked for
    budget = mp0.resident_bytes + int(mp0.peak_bytes * RECOMPUTE_SHARE)
    cp = compile_program(gp, "cuda", "float32", memory_budget=budget, memory_dims={"B": 8}, recompute=True)
    assert cp.recompute_report and cp.report.counts()["recompute"] >= len(cp.recompute_report) // 2
    mp = cp.memory_plan({"B": 8})
    assert mp.total_bytes <= budget
    out = cp(inputs)                       # check run: every recomputed value compared bit for bit
    assert all(torch.equal(a, b) for a, b in zip(out, ref))
    cp(inputs)
    _, req, out = _measure(lambda: cp(inputs))
    # planned with the tensors: the params are program inputs, and given dims alone their storage
    # offsets are unknown, so a library step reading a weight plans its aligned copy as a bound. Since
    # the projections write over their residual (memory._product_epilogue, 2026-12-07) the peak is at
    # such a step (d_add_9: the bound is the 64 KiB weight copy the aligned call never makes)
    assert req == cp.memory_plan(inputs, rounding=False).peak_bytes
    assert cp.memory_plan({"B": 8}, rounding=False).peak_bytes >= req
    assert all(torch.equal(a, b) for a, b in zip(out, ref))
    assert "recomputed" in mp.to_text()


@gpu
def test_recompute_check_catches_a_corrupted_recompute():
    """The class of pytorch#201158: storage reuse changes a value that is recomputed or cached.
    Here one input of a recomputed kernel is changed just before the recompute."""
    from truestar.compiler import compile_program, runtime as R
    gp, inputs = _lm()
    mp0 = compile_program(gp, "cuda", "float32").memory_plan({"B": 8})
    cp = compile_program(gp, "cuda", "float32", memory_budget=mp0.resident_bytes + int(mp0.peak_bytes * RECOMPUTE_SHARE),
                         memory_dims={"B": 8}, recompute=True)
    victim = next(s for s in cp.plan.steps if isinstance(s, R.RecomputeStep) and s.producer.kind == "kernel")
    run = victim.producer.run

    def corrupted(env, rt):
        s = victim.producer.in_slots[0]
        env[s] = env[s] * 1.5 + 0.25        # what a stale or reused buffer would hand the recompute
        run(env, rt)
    victim.run = corrupted
    with pytest.raises(R.RecomputeMismatchError) as e:
        cp(inputs)
    assert "[TS421]" in str(e.value) and e.value.stage == "recompute"


@gpu
def test_every_planned_in_place_write_happens(monkeypatch):
    """The plan and the runtime agree on every in place write: on a plain call of a training program
    the number of in place launches equals the plan's count. (An expand view, which does not cover
    its storage, was once planned in place; the guard refused it and the plan was off.)"""
    from truestar.compiler import compile_program, runtime as R
    gp, inputs = _lm()
    cp = compile_program(gp, "cuda", "float32", graphs="off")  # measures the ordinary call's own allocations
    planned = cp.memory_plan({"B": 8}).inplace_steps
    assert planned > 0
    cp(inputs)
    calls = []
    real = R.KernelStep.run_into
    monkeypatch.setattr(R.KernelStep, "run_into", lambda self, env, rt, j: (calls.append(self.name),
                                                                         real(self, env, rt, j))[1])
    cp(inputs)
    assert len(calls) == planned


@gpu
def test_each_tf32_variant_has_its_own_plan_and_budget_check():
    """A program that follows PyTorch's TF32 setting builds a variant per setting; each variant is
    planned, budget checked and measured on its own."""
    from truestar.compiler import compile_program
    _, shape, prog = _prog("mlp")
    probe = compile_program(prog, "cuda", "float32", allow_tf32=False)
    budget = probe.memory_plan({"B": 64}).total_bytes + 2 ** 20
    cp = compile_program(prog, "cuda", "float32", memory_budget=budget, memory_dims={"B": 64})
    x = torch.randn(33, *shape, device="cuda")
    prev = torch.backends.cuda.matmul.allow_tf32
    plans = {}
    try:
        for tf32 in (False, True):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            cp([x])
            assert bool(cp.opts.allow_tf32) == tf32
            assert cp.memory_plan_at_compile is not None          # this variant's own budget check
            plan = cp.plan
            cp([x])
            _, req, _ = _measure(lambda: cp([x]))
            assert req == cp.memory_plan({"B": 33}, rounding=False).peak_bytes
            plans[tf32] = plan
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    assert plans[False] is not plans[True]


def test_plan_without_data_covers_index_steps():
    # The dry run feeds index steps (gather, from cross entropy) a stand in runtime; it once lacked
    # the `node` the index range check records, so memory_plan raised AttributeError on any
    # program with a gather.
    import truestar
    from truestar import Tensor, ops
    from truestar import nn as tnn
    from truestar.compiler import compile_program

    net = tnn.Linear(16, 4)

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", 16], y: Tensor["B", "i64"]) -> Tensor[()]:
        # the gather chain nn.cross_entropy emitted before 2026-12-01 (it is one fused op now)
        logp = ops.log_softmax(net(p, x), dim=-1)
        return ops.mean(-ops.gather(logp, 1, ops.reshape(y, [y.shape[0], 1])))

    prog = loss.program
    assert any(n.op == "gather" for n in prog.nodes)
    plan = compile_program(prog, "cpu", "float32").memory_plan({"B": 8})
    assert plan.peak_bytes > 0



@gpu
def test_library_left_factor_copy_is_planned(monkeypatch):
    """A linear on a permuted [S, B, E] activation in the library slot (Lumen's float32 GEMM) copies
    its left factor in row order inside the call (library.views). Fails before: the planner counted
    only the slot's reserve, so the step measured exactly that copy (S * B * E * 4 bytes) above its
    plan (the TinyLM in_proj, 64 KiB at B 8). After: the copy sits in the step's reservation, which
    the plan already counts: planned requested peak == measured."""
    from truestar.compiler import compile_program
    from truestar.ir.core import Builder
    from truestar.kernel import compiler as KC
    monkeypatch.setattr(KC.CompiledKernel, "_route_choice",
                        lambda self, got, L, form, canon, mats: ({"LIB": 1}, {}))
    # the forced choice must not reach the persistent tune cache: tune.store writes even with the
    # compile cache off, and its key is shared by every 64 -> 192 linear (test_memory attention's qkv
    # loaded LIB from it and its plan made before the duel no longer matched, 2026-12-01)
    monkeypatch.setattr(KC.tune, "store", lambda key, cfg, record: None)
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    b = Builder("libcopy")
    x = b.input("x", torch.float32, ("B", 32, 64))
    w = b.param("w", torch.randn(192, 64, generator=torch.Generator().manual_seed(0)))
    t = b.op("permute", x, dims=[1, 0, 2])
    y = b.op("linear", t, w, None)
    prog = b.build([y])
    cp = compile_program(prog, "cuda", "float32", graphs="off")
    x8 = torch.randn(8, 32, 64, device="cuda")
    cp([x8])
    cp([x8])
    requested = cp.memory_plan({"B": 8}, rounding=False)
    _, req, _ = _measure(lambda: cp([x8]))
    assert req == requested.peak_bytes, (req, requested.peak_bytes, req - requested.peak_bytes)


@gpu
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("permuted", [True, False])
@pytest.mark.parametrize("B", [8, 5])
def test_library_step_plans_what_its_call_allocates(monkeypatch, permuted, B, offset):
    """A linear the duel gave to the library slot (Lumen's float32 GEMM) allocates only Lumen's split
    partials and, for a left factor without a 2D view, its row order copy (library.run since
   ); the aligned copy of a misaligned operand is made only then. Fails before (base
    a03446c7): the plan held the step's whole reservation (library.reserve_elems: split partials, the
    left factor, the bias and an output sized residual), 197376 bytes over the measured peak at B 8
    with the copy, 262912 without it. Fails at e41e77ab: the plan read alignment
    from the planner's meta tensors (offset 0), so an input passed 4 bytes into a buffer (offset 1)
    measured its left factor copy above the plan (262144 vs 196608 at B 8). After: exact where the
    left factor is copied in row order (always aligned); a program input read in place gets its
    aligned copy planned as a bound, so the plan equals the misaligned call and holds that one copy
    over an aligned call; never below the measured peak."""
    from truestar.compiler import compile_program
    from truestar.ir.core import Builder
    from truestar.kernel import compiler as KC
    monkeypatch.setattr(KC.CompiledKernel, "_route_choice",
                        lambda self, got, L, form, canon, mats: ({"LIB": 1}, {}))
    # the forced choice must not reach the persistent tune cache: tune.store writes even with the
    # compile cache off, and its key is shared by every 64 -> 192 linear (test_memory attention's qkv
    # loaded LIB from it and its plan made before the duel no longer matched, 2026-12-01)
    monkeypatch.setattr(KC.tune, "store", lambda key, cfg, record: None)
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    b = Builder("libplan")
    x = b.input("x", torch.float32, ("B", 32, 64))
    w = b.param("w", torch.randn(192, 64, generator=torch.Generator().manual_seed(1)))
    bias = b.param("bias", torch.randn(192, generator=torch.Generator().manual_seed(2)))
    t = b.op("permute", x, dims=[1, 0, 2]) if permuted else x
    y = b.op("linear", t, w, bias)
    prog = b.build([y])
    cp = compile_program(prog, "cuda", "float32", graphs="off")
    store = torch.randn(B * 32 * 64 + offset, device="cuda")
    xb = store[offset:].view(B, 32, 64)
    assert (xb.data_ptr() % 16 != 0) == bool(offset)
    cp([xb])
    cp([xb])
    requested = cp.memory_plan({"B": B}, rounding=False)
    _, req, _ = _measure(lambda: cp([xb]))
    bound = 0 if permuted or offset else B * 32 * 64 * 4     # the planned copy an aligned call skips
    assert req <= requested.peak_bytes, (req, requested.peak_bytes, req - requested.peak_bytes)
    assert requested.peak_bytes - req == bound, (req, requested.peak_bytes, requested.peak_bytes - req, bound)


@gpu
@pytest.mark.parametrize("K,N", [(1024, 1024), (4096, 512)])
def test_plan_before_tuning_bounds_the_call_and_is_exact_after(monkeypatch, tmp_path, K, N):
    """a contraction whose launch config a tuning search picks at the first launch
    (split K partials) was planned without its workspace before that launch (only a note), 1048576
    planned vs 3149824 measured at K = N = 1024, 524288 vs 5244928 at 4096 x 512: the plan of a never
    launched program was not an upper bound. After: the step holds the largest workspace of the
    search's candidates before the first launch (an upper bound, with a note saying so), and the
    chosen config's exactly after it. Fresh tune cache (TRUESTAR_CACHE_DIR), so the search is
    pending; natural duels and searches, nothing forced."""
    from truestar.compiler import compile_program
    from truestar.ir.core import Builder
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    b = Builder(f"tuneplan_{K}_{N}")
    x = b.input("x", torch.float32, ("B", 32, K))
    w = b.param("w", torch.randn(N, K, generator=torch.Generator().manual_seed(1)))
    bias = b.param("bias", torch.randn(N, generator=torch.Generator().manual_seed(2)))
    y = b.op("linear", x, w, bias)
    cp = compile_program(b.build([y]), "cuda", "float32", graphs="off")
    xb = torch.randn(8, 32, K, device="cuda")
    before = cp.memory_plan([xb], rounding=False)
    before_dims = cp.memory_plan({"B": 8}, rounding=False)
    cp([xb])
    cp([xb])
    after = cp.memory_plan([xb], rounding=False)
    _, req, _ = _measure(lambda: cp([xb]))
    assert req <= before.peak_bytes, ("before", req, before.peak_bytes, before.notes)
    assert req <= before_dims.peak_bytes, ("before dims", req, before_dims.peak_bytes)
    assert req == after.peak_bytes, ("after", req, after.peak_bytes, after.notes)
    assert not any("bounded" in n or "first launch" in n for n in after.notes), after.notes


@gpu
def test_recompute_training_grad_with_accept_ill_conditioned():
    """A training gradient program with relu near-ties compiles with accept_ill_conditioned=True."""
    from truestar import train as T
    from truestar.compiler import compile_program
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.TransformerEncoderLayer(256, 4, 1024, dropout=0.0, batch_first=True),
        nn.Linear(256, 512),
    ).eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 128, 256),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    cp = compile_program(gp, "cuda", "float32", accept_ill_conditioned=True)
    x = torch.randn(4, 128, 256, device="cuda")
    y = torch.randint(0, 512, (4, 128), device="cuda")
    params = [dict(model.named_parameters())[n].detach().cuda() for n in names]
    outs = cp([x, y] + params)
    assert len(outs) > 0


@gpu
def test_plan_reads_the_storage_order_of_ordered_outputs():
    """An attention output (and the attention backward's stacked gradients) is stored in the dim
    order its layout readers view without a copy (layout_chain.choose_source_orders). The plan lays
    the value out the same way, so those readers are views in the plan as in the call. Before
    (2026-12-07), the dry run made every output contiguous, planned a 64 KiB copy at each merge of
    the heads and 192 KiB at each attention gradient (the plain LM step: 2965892 bytes planned
    against 2770328 requested), and that excess decided the recompute and offload test peaks."""
    from truestar.compiler import compile_program
    from truestar.compiler import runtime as R
    gp, inputs = _lm()
    cp = compile_program(gp, "cuda", "float32", graphs="off")    # the ordinary call's own allocations
    ordered = [s for s in cp.plan.steps if (isinstance(s, R.KernelStep) and getattr(s.ck, "out_orders", None))
               or (isinstance(s, R.IndexStep) and s.attrs.get("out_order") is not None)]
    assert len(ordered) >= 2, "the LM step no longer stores an output in another order"
    cp(inputs)
    _, req, _ = _measure(lambda: cp(inputs))
    assert req == cp.memory_plan(inputs, rounding=False).peak_bytes


@gpu
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_linear_cross_entropy_workspace_counts_its_small_temporaries(bias, reduction):
    """linear_workspace_bytes lists every temporary the fused head allocates next to its block
    buffers: the bias gradient's row of ones, the mean's count and scales, the loss sum. Before
    (2026-12-07) those were left out and the LM step's plan was 1044 bytes under the call there.
    float32 (the LM step's dtype) is exact; a 16 bit head is within a few bytes either way."""
    from truestar.compiler.fused_ce import linear_cross_entropy, linear_workspace_bytes
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(256, 64, generator=g, device="cuda")
    w = torch.randn(96, 64, generator=g, device="cuda") * 0.1
    b = torch.randn(96, generator=g, device="cuda") if bias else None
    t = torch.randint(0, 96, (256,), generator=g, device="cuda")
    linear_cross_entropy(x, w, b, t, reduction, -100, grads=True)
    peak, req, out = _measure(lambda: linear_cross_entropy(x, w, b, t, reduction, -100, grads=True))
    outs = sum(o.numel() * o.element_size() for o in out)
    ws = linear_workspace_bytes(x, w, True, bias=b, target=t, reduction=reduction)
    assert req == outs + sum(ws)


def test_cpu_plan_keeps_kernel_outputs_contiguous_as_the_cpu_backend_stores_them():
    """The storage order a program asks of an attention output is honored by the Triton and Metal
    launches only; the CPU backend stores it contiguous, so a reshape of it copies there and the
    plan must count that copy. Each layout step of the LM step on the CPU: planned as a view
    exactly when the call returns a view."""
    from truestar import train as T
    from truestar.compiler import compile_program
    from truestar.compiler import runtime as R
    torch.manual_seed(0)
    model = TinyLM(d=32, layers=1, vocab=48).eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 32),), dynamic_shapes=({0: Dim("B", max=8)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    inputs = [torch.randn(4, 16, 32), torch.randint(0, 48, (4, 16))] + \
        [dict(model.named_parameters())[n].detach() for n in names]
    cp = compile_program(gp, "cpu", "float32")
    assert any(isinstance(s, R.KernelStep) and getattr(s.ck, "out_orders", None) for s in cp.plan.steps)
    cp(inputs)
    views = {}
    for i, s in enumerate(cp.plan.steps):
        if isinstance(s, R.ImplStep) and s.in_slots:
            def run(env, rt, _f=s.run, _s=s, _i=i):
                _f(env, rt)
                views[_i] = env[_s.out].untyped_storage().data_ptr() == env[_s.in_slots[0]].untyped_storage().data_ptr()
            s.run = run
    cp(inputs)
    metas = M.input_metas(cp, inputs)[1]
    facts, _ = M.dry_run(cp.plan, cp.plan.table.evaluate((4,)), {"B": 4}, metas)
    assert views
    assert {i: all(nb == 0 for _, nb, _ in facts[i].writes) for i in views} == views


_FIRST_IMPORT = r"""
import sys, torch
from torch.utils._python_dispatch import TorchDispatchMode
case, keep = sys.argv[1], []

class Keeps(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        keep.append(out)
        return out

if case == "mode":
    with Keeps():
        from truestar.compiler import memory as M
else:
    import truestar.compiler    # outside the profile: CPython 3.12.3 breaks a module level comprehension
    assert "truestar.compiler.memory" not in sys.modules   # whose frame locals a profile function reads
    sys.setprofile(lambda frame, event, arg: frame.f_locals)
    from truestar.compiler import memory as M
    sys.setprofile(None)
env = [torch.randn(8)]
print(M.sole_owner(env[0]), M._owner_counts(env[0]))
"""


@pytest.mark.parametrize("case", ["mode", "profile"])
def test_sole_owner_holds_wherever_the_module_is_first_imported(case):
    """Fail before (2026-12-09): the runtime guard's calibration ran at this module's first import,
    in whatever context that was. Imported under a dispatch mode that keeps its outputs it read
    (5, 3), under a profile function that reads frame locals (6, 2), against the (4, 2) every
    later slot shows: nothing was written in place again in that process (on the GPU suite every
    donated input got a new buffer, tests/test_train_step_speed.py, tests/test_view_fusion.py)."""
    import os
    import subprocess
    import sys
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", _FIRST_IMPORT, case], capture_output=True, text=True, env=env,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[0] == "True", r.stdout


_AFTER_DYNAMO = r"""
import torch
import torch._dynamo.config as dcfg
from truestar import verify as V
from truestar.compiler import memory as M
V.RECOMPILE_LIMIT = 2
with dcfg.patch(recompile_limit=1):
    cand = V.compiled(lambda x: torch.softmax(x, -1), backend="eager")
    rep = V.verify(lambda x: torch.softmax(x, -1), cand, (torch.randn(4, 33),), device="cpu",
                   symbolic=False, protocols=[])
env = [torch.randn(8)]
print(M.sole_owner(env[0]), rep.status, M.sole_owner(env[0], M._CONTROL[0]), M._owner_counts(env[0]))
"""


def test_sole_owner_holds_after_a_compiled_candidate_past_the_recompile_limit():
    """Fail before (2026-12-09): after verify judged a torch.compile candidate past dynamo's recompile
    limit (tests/test_edge_tools.py) a tensor held by one slot read (6, 2) for the rest of the process
    (CPython 3.12, torch 2.11 to 2.15) against the (4, 2) calibrated at import: nothing was written
    in place again, and the GPU suite's worker that ran test_edge_tools.py first failed
    test_view_fusion.py's memory plan and test_train_step_speed.py's donated buffers."""
    import os
    import subprocess
    import sys
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", _AFTER_DYNAMO], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    # the one argument form and the runtime's form (the control passed beside the tensor) both hold
    assert r.stdout.split()[:3] == ["True", "divergent", "True"], r.stdout
