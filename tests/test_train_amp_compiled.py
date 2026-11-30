"""Compiled mixed precision training steps (docs/TRAINING.md, Mixed precision, compiled; TS1480).

* an autocast step compiles with ``mixed=True``: the policy's casts, contractions and activations
  run in bfloat16 or float16 (float32 accumulation), the master weights, optimizer state, loss and
  loss scale stay float32 islands, nothing falls back;
* the end to end check holds each float32 output to a bar derived for the declared mixed precision
  (4x an independent evaluation rounded to the declared dtypes, at least the float32 bar), which is
  far tighter than the 16 bit working bar: master weights rounded to 16 bits and a missing unscale
  are refused (TS1480), the declared rounding is not (no false alarm over many verified steps);
* the compiled step follows torch.autocast with torch.amp.GradScaler, including skipped steps,
  and is bitwise identical run to run.

The CPU rows run the numba kernels; the same tests run on CUDA when a GPU is present.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.compiler.runtime import ProgramMismatchError
from truestar.train.compiled import CompiledTrainStep

pytest.importorskip("numba")
CUDA = torch.cuda.is_available() and torch.cuda.device_count() > 0
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])
LOW = [torch.bfloat16, torch.float16]


def _mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 10)).eval()


def _step(model, opt, dtype, scaler="auto"):
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
    return T.build_train_step(prog, T.CrossEntropy(), opt, params=model, amp=T.AutocastPolicy(dtype), scaler=scaler)


def _batch(n=16, seed=1, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 32, generator=g) * scale, torch.randint(0, 10, (n,), generator=g)


def _short(dtype):
    return str(dtype).replace("torch.", "")


@pytest.mark.parametrize("dtype,device", [
    pytest.param(t, d, id=f"{_short(t)}-{d}",
                 marks=[pytest.mark.slow] if (t, d) == (torch.float16, "cpu") else [])
    for d in DEVICES for t in LOW])   # one case is in the slow tier (.test_durations)
def test_mixed_step_keeps_float32_masters_and_runs_low_precision_contractions(device, dtype):
    cs = CompiledTrainStep(_step(_mlp(), T.SGD(1e-2, momentum=0.9), dtype), device)
    assert cs.cp.opts.mixed and cs.cp.opts.dtype == _short(dtype)
    kinds = [s.kind for _, s in cs.cp.plan.all_steps()]
    assert "fallback" not in kinds, cs.cp.report
    copies = set(cs.step_def.weight_copies.values())    # empty unless the step asks for copies
    for n, t in cs.carried_state().items():
        # params, momentum, step, loss scale: float32 islands; a weight's copy: the policy dtype
        assert t.dtype == (dtype if n in copies else torch.float32), (n, t.dtype)
    # the linear kernels read the policy's low precision casts of the master weights
    casts = [n for _, s in cs.cp.plan.all_steps() if s.kind == "kernel" for n in s.nodes if n.op == "cast"]
    # the forward casts the master weight (or, with weight copies, the copy is made from the new weight)
    assert any(n.output.type.dtype == dtype and n.inputs[0].name.startswith("0.weight") for n in casts)
    x, y = _batch()
    loss, norm, nonfinite = cs(x.to(device), y.to(device), lr=1e-2)
    assert loss.dtype == torch.float32 and not bool(nonfinite)
    bars = [b for b in cs.cp.mixed_bounds if b]
    # the master weights are held far tighter than the 16 bit working bar the check used before
    new = [b for b in bars if b["output"].endswith(("_new", "_kept")) and "momentum" not in b["output"]]
    assert new and all(b["bar"] < cs.cp.end_to_end_tolerance() / 10 for b in new), new


def _inputs(step, x, y, device, lr=1e-2):
    b = {step.batch_inputs[0]: x.to(device), step.batch_inputs[1]: y.to(device)}
    out = []
    for v in step.program.inputs:
        if v.name in b:
            out.append(b[v.name])
        elif v.name == "lr":
            out.append(torch.tensor(lr, dtype=torch.float32, device=device))
        else:
            t = step.initial[v.name]
            out.append(t.to(device, torch.float32 if t.dtype.is_floating_point else t.dtype))
    return out


def _corrupt(cp, fn):
    orig = cp.plan.run

    def run(*a, **kw):
        return fn(orig(*a, **kw))
    cp.plan.run = run
    return orig


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", LOW, ids=_short)
def test_master_weights_rounded_to_16_bits_are_refused(device, dtype):
    """A fault after every region check passed: the updated master weight comes back rounded to
    the working dtype (a wrong cast, or an island stored in 16 bits). Its error is below the 16 bit
    working bar the check used before (so it was accepted), and far over the declared precision bar."""
    from truestar.compiler import compile_program
    step = _step(_mlp(), T.SGD(1e-2, momentum=0.9), dtype)
    cp = compile_program(step.program, device, _short(dtype), mixed=True)
    k = [v.name for v in step.program.outputs].index("2.weight_new" if dtype == torch.bfloat16 else "2.weight_kept")

    def wrong_cast(outs):
        outs[k] = outs[k].to(dtype).to(outs[k].dtype)
        return outs
    orig = _corrupt(cp, wrong_cast)
    x, y = _batch()
    with pytest.raises(ProgramMismatchError, match=r"TS1480[\s\S]*2\.weight") as e:
        cp(_inputs(step, x, y, device))
    assert e.value.error < cp.end_to_end_tolerance()     # the working precision bar passed it
    cp.plan.run = orig
    cp(_inputs(step, x, y, device))
    assert cp.verified


@pytest.mark.parametrize("device", DEVICES)
def test_missing_unscale_is_refused(device):
    """float16 with loss scaling: the momentum (the first step's gradient) and the update come back
    as if the gradients were not divided by the scale. Refused, whatever the scale (here 2, so the
    outputs are only 2x off)."""
    from truestar.compiler import compile_program
    step = _step(_mlp(), T.SGD(1e-2, momentum=0.9), torch.float16, scaler=T.LossScaler(init_scale=2.0))
    cp = compile_program(step.program, device, "float16", mixed=True)
    names = [v.name for v in step.program.outputs]
    w, m = names.index("2.weight_kept"), names.index("2.weight.momentum_buffer_kept")
    w0 = step.initial["2.weight"].to(device)

    def no_unscale(outs):
        outs[m] = outs[m] * 2.0
        outs[w] = w0 - (w0 - outs[w]) * 2.0
        return outs
    orig = _corrupt(cp, no_unscale)
    x, y = _batch()
    with pytest.raises(ProgramMismatchError, match="TS1480"):
        cp(_inputs(step, x, y, device))
    cp.plan.run = orig
    cp(_inputs(step, x, y, device))
    assert cp.verified


def _torch_amp_run(model, dtype, steps, device, scaler_kw, data):
    """torch.autocast + torch.amp.GradScaler, SGD momentum, float32 master weights."""
    m = copy.deepcopy(model).to(device)
    opt = torch.optim.SGD(m.parameters(), lr=1e-2, momentum=0.9)
    sc = torch.amp.GradScaler(device, enabled=dtype == torch.float16, **scaler_kw)
    losses, skips = [], []
    for x, y in data[:steps]:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device, dtype=dtype):
            out = m(x)
        loss = F.cross_entropy(out.float(), y)
        opt.zero_grad()
        sc.scale(loss).backward()
        before = sc.get_scale() if dtype == torch.float16 else None
        sc.step(opt)
        sc.update()
        skips.append(dtype == torch.float16 and sc.get_scale() < before)
        losses.append(loss.item())
    return m, losses, skips, sc.get_scale() if dtype == torch.float16 else None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", LOW, ids=_short)
def test_compiled_mixed_step_follows_torch_amp_and_is_bitwise_run_to_run(device, dtype):
    """20 steps against torch.autocast + GradScaler (growth_interval 3 and an input scaled into
    float16 overflow, so the scale grows and steps are skipped), every call verified."""
    model = _mlp()
    scaler_kw = {"growth_interval": 3, "init_scale": 2.0 ** 15}
    big = 3e3 if dtype == torch.float16 else 1.0   # one batch overflows float16 (a skipped step)
    data = [_batch(seed=k, scale=(big if k == 7 else 1.0)) for k in range(20)]
    sc = T.LossScaler(growth_interval=3, init_scale=2.0 ** 15) if dtype == torch.float16 else None
    runs = []
    for _ in range(2):
        cs = CompiledTrainStep(_step(model, T.SGD(1e-2, momentum=0.9), dtype, scaler=sc), device, verify="all")
        losses, skips = [], []
        for x, y in data:
            loss, _, nonfinite = cs(x.to(device), y.to(device), lr=1e-2)
            losses.append(loss.item())
            skips.append(bool(nonfinite))
        runs.append((cs, losses, skips))
    (a, la, sa), (b, lb, sb) = runs
    for n, t in a.carried_state().items():
        assert torch.equal(t.view(torch.int32) if t.dtype == torch.float32 else t,
                           b.carried_state()[n].view(torch.int32) if t.dtype == torch.float32 else b.carried_state()[n]), n
    assert la == lb
    tm, tl, ts, tscale = _torch_amp_run(model, dtype, 20, device, scaler_kw, data)
    if dtype == torch.float16:
        assert sa == ts and any(sa), (sa, ts)
        assert a.carried_state()["amp.scale"].item() == tscale
    for k, (u, v) in enumerate(zip(la, tl)):
        assert abs(u - v) <= 3e-2 * max(1.0, abs(v)), (k, u, v)
    got = a.params()
    for n, p in tm.named_parameters():
        p = p.detach().float()
        err = ((got[n].float() - p).abs().max() / p.abs().max()).item()
        assert err < 2e-2, (n, err)


# ----------------------------------------------------------------------------- stochastic rounding


def _sr_program(n):
    from truestar.ir.core import Program
    e = T.Editor(Program("sr", [], [], {}, [], [], {}), "sr")
    v = e.input("v", torch.float32, (n,))
    key = e.input("key", torch.int64, ())
    return e.build([T.amp.stochastic_round(e, v, key, "test.sr")])


def _bf16_neighbours(v):
    """lo (|v| rounded toward zero to bfloat16, with v's sign) and the next bfloat16 away from zero."""
    b = v.to(torch.bfloat16).float()
    lo = torch.where(b.abs() > v.abs(), torch.nextafter(b.to(torch.bfloat16), torch.zeros_like(b).to(torch.bfloat16)).float(), b)
    hi = torch.where(lo == v, lo, torch.nextafter(lo.to(torch.bfloat16),
                                                    (lo * 2 + torch.sign(v)).to(torch.bfloat16)).float())
    return lo, hi


def test_stochastic_round_is_a_neighbour_unbiased_and_bitwise_across_backends():
    from truestar.compiler import compile_program
    g = torch.Generator().manual_seed(0)
    v = torch.cat([torch.randn(2000, generator=g) * 10.0 ** torch.randint(-6, 6, (2000,), generator=g),
                   torch.tensor([0.0, -0.0, 1.0, -2.0, 0.5, 2.0 ** -126, 3.0, 1.0 + 2.0 ** -9, -(1.0 + 2.0 ** -9)])])
    prog = _sr_program(v.numel())
    cp = compile_program(prog, "cpu", "bfloat16", mixed=True)
    lo, hi = _bf16_neighbours(v)
    ups = torch.zeros_like(v)
    for k in range(64):
        key = torch.tensor(k * 7919 + 1, dtype=torch.int64)
        (r,) = ir.run(prog, v, key)
        (c,) = cp([v, key])
        assert c.dtype == torch.bfloat16
        assert torch.equal(c.float().view(torch.int32), r.float().view(torch.int32)), k   # bitwise = reference
        rf = r.float()
        assert bool(((rf == lo) | (rf == hi)).all())
        ups += (rf == hi) & (hi != lo)
    exact = lo == v
    assert bool((ups[exact] == 0).all())                     # bfloat16 numbers stay as they are
    # unbiased: P(up) = (|v| - |lo|) / (|hi| - |lo|); 64 draws per value, so check the mean over values
    gap = (hi - lo).abs()
    p = torch.where(exact, torch.zeros_like(v), (v - lo).abs() / torch.where(exact, torch.ones_like(gap), gap))
    m = ~exact
    assert abs((ups[m] / 64 - p[m]).mean().item()) < 0.01
    # 1 + 2^-9 sits a quarter of the way to 1 + 2^-7: up about 25% of the time
    i = v.numel() - 2
    assert 0.05 < ups[i].item() / 64 < 0.5


@pytest.mark.parametrize("device", DEVICES)
def test_bfloat16_weights_with_keyed_stochastic_rounding(device):
    """weights='bfloat16_sr': bfloat16 params, no float32 copy, float32 momentum; every call
    verified; two runs bitwise equal; the loss follows the float32 master run."""
    model = _mlp()
    data = [_batch(seed=k) for k in range(12)]

    def run(weights):
        prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
        st = T.build_train_step(prog, T.CrossEntropy(), T.SGD(5e-2, momentum=0.9), params=model,
                                amp=T.AutocastPolicy(torch.bfloat16), weights=weights, sr_seed=7)
        cs = CompiledTrainStep(st, device, verify="all")
        losses = [cs(x.to(device), y.to(device), lr=5e-2)[0].item() for x, y in data]
        return cs, losses

    a, la = run("bfloat16_sr")
    b, lb = run("bfloat16_sr")
    m, lm = run("float32")
    assert a.carried_state()["0.weight"].dtype == torch.bfloat16
    assert a.carried_state()["0.weight_f32.momentum_buffer"].dtype == torch.float32
    for n, t in a.carried_state().items():
        u = b.carried_state()[n]
        assert torch.equal(t.view(torch.int16) if t.dtype == torch.bfloat16 else t, 
                           u.view(torch.int16) if u.dtype == torch.bfloat16 else u), n
    assert la == lb
    assert la[-1] < la[0]
    for k, (u, v) in enumerate(zip(la, lm)):
        assert abs(u - v) <= 3e-2 * max(1.0, abs(v)), (k, u, v)


# ----------------------------------------------------------------------------- speed work (2026-11-25)


@pytest.mark.parametrize("device", DEVICES)
def test_gradient_cast_up_is_read_as_16_bits_by_every_reader(device):
    """A 16 bit weight gradient cast up to its float32 master's dtype is read by the optimizer
    update, the gradient norm and the non finite check. No kernel of its own: each reader casts the
    16 bit gradient itself (half the bytes), and the step still verifies end to end."""
    cs = CompiledTrainStep(_step(_mlp(), T.SGD(1e-2, momentum=0.9), torch.bfloat16), device)
    x, y = _batch()
    cs(x.to(device), y.to(device), lr=1e-2)
    alone = [s for _, s in cs.cp.plan.all_steps() if s.kind == "kernel"
             and all(n.op == "cast" for n in s.nodes) and s.nodes[-1].output.type.dtype == torch.float32]
    assert not alone, [s.name for s in alone]
    readers = [s for _, s in cs.cp.plan.all_steps() if s.kind == "kernel"
               and any(n.op == "cast" and n.output.name.startswith("d_cast") for n in s.nodes)]
    # three readers per gradient; since 2026-11-28 the update kernel of a matrix parameter on CUDA
    # also stores the row sums and row flags, so one kernel holds all three reads (_row_groups)
    fused = [s for s in readers if {"sum", "any"} <= {n.op for n in s.nodes}]
    assert len(readers) >= 3 and (device != "cuda" or fused)


class _HeadMSE(T.MSE):
    """MSE over every position but the last: the loss slices its float32 input, so the gradient pads
    the dropped position with zeros (a cat with a constant full, both float32 islands)."""

    def targets(self, outputs):
        t = outputs[self.output].type
        return [("target", t.dtype, (t.shape[0], t.shape[1] - 1) + tuple(t.shape[2:]))]

    def emit(self, e, outputs, targets):
        x = outputs[self.output]
        x = e.op("slice", x, dim=1, start=0, end=x.type.shape[1] - 1, step=1, name="head_pred")
        return super().emit(e, [x], targets)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", LOW, ids=_short)
def test_float32_island_cat_is_a_kernel(device, dtype):
    """A slice of a float32 island value pads its gradient back with zeros: cat of the gradient and a
    constant full, both float32 islands of a 16 bit program. Both rules refused islands, so the cat
    ran as a torch copy step and the full as its own step; both are kernels now and the step still
    verifies end to end."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 24)).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 8, 16),), dynamic_shapes=({0: Dim("B", max=16)},))
    st = T.build_train_step(prog, _HeadMSE(), T.SGD(1e-2, momentum=0.9), params=model,
                            amp=T.AutocastPolicy.cuda(dtype))
    cs = CompiledTrainStep(st, device)
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(4, 8, 16, generator=g), torch.randn(4, 7, 24, generator=g)
    for _ in range(2):
        cs(x.to(device), y.to(device), lr=1e-2)
    assert cs.cp.verified
    kinds = {(type(s).__name__, s.nodes[0].op if s.nodes else "") for _, s in cs.cp.plan.all_steps()}
    assert ("ImplStep", "cat") not in kinds
    assert any(s.kind == "kernel" and {"cat", "full"} <= {n.op for n in s.nodes} for _, s in cs.cp.plan.all_steps())


@pytest.mark.parametrize("device", DEVICES)
def test_causal_lm_loss_reads_the_logits_in_place(device):
    """CausalLM gives the last position the ignore index instead of slicing it off: the logits are
    read as [B T, V] without a copy and the gradient needs no zero padding (no slice, no cat of the
    logits' size). Loss and gradients equal torch's next token cross entropy in float64."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 24)).double().eval()
    g = torch.Generator().manual_seed(2)
    x, tok = torch.randn(3, 9, 16, generator=g).double(), torch.randint(0, 24, (3, 9), generator=g)
    tok[1, 4] = -100
    prog = ir.import_module(copy.deepcopy(model), (x,))
    from truestar.train.losses import attach_loss
    lp, _ = attach_loss(prog, T.CausalLM())
    assert not any(n.op == "slice" and n.output.type.rank == 3 for n in lp.nodes)
    assert not any(n.op == "cat" and n.output.type.dtype.is_floating_point for n in lp.nodes)
    got = ir.run(lp, x, tok)[0]
    out = model(x)
    ref = F.cross_entropy(out[:, :-1].reshape(-1, 24), tok[:, 1:].reshape(-1))
    assert abs(got.item() - ref.item()) < 1e-13
    fm = copy.deepcopy(model).float()
    fprog = ir.import_module(copy.deepcopy(fm), (x.float(),))
    cs = CompiledTrainStep(T.build_train_step(fprog, T.CausalLM(), T.SGD(1e-2), params=fm), device)
    cs(x.float().to(device), tok.to(device), lr=1e-2)
    assert cs.cp.verified


def test_cotangent_takes_its_values_dtype():
    """A bfloat16 value read by a float32 add gets a bfloat16 cotangent (torch's autograd casts on
    every edge): the backward matmuls of a mixed encoder layer run in 16 bits, and attention_grad,
    which takes one dtype, builds at all."""
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True).eval()
    prog = ir.import_module(copy.deepcopy(layer), (torch.randn(2, 8, 32),), dynamic_shapes=({0: Dim("B", max=16)},))
    st = T.build_train_step(prog, T.MSE(), T.SGD(1e-2), params=layer, amp=T.AutocastPolicy.cuda(torch.bfloat16))
    mm = [n for n in st.program.nodes if n.op == "matmul" and n.output.name.startswith("d_")]
    assert mm
    for n in mm:
        assert {x.type.dtype for x in n.inputs if x is not None} == {torch.bfloat16}, n.output.name
    assert any(n.op == "attention_grad" for n in st.program.nodes)


def test_full_reduction_is_not_recomputed_by_every_program():
    """A sum over every element read by an elementwise kernel over a large output is refused as one
    kernel (it was recomputed per program: 53 ms for a mean's gradient over 2 x 256 x 512)."""
    from truestar import kernel as K
    from truestar.kernel.triton_backend import Unschedulable, plan
    n = 4096
    buf = K.Buffer("x", (n,), "float32")
    i, r = K.axis("i", n), K.axis("r", n)
    total = K.reduce_sum(r, K.Load(buf, (r,)))
    k = K.kernel("k", [K.output("o", (i,), K.Load(buf, (i,)) / total, "float32")])
    with pytest.raises(Unschedulable, match="recomputed by every program"):
        plan(k)


@pytest.mark.parametrize("device", DEVICES)
def test_float16_mean_over_more_than_65504_elements(device):
    """A mean over [B, 256, 512] divides by 131072 B: the constant is a float32 island value and
    must not saturate to float16's 65504 (that doubled every gradient of a float16 step)."""
    torch.manual_seed(0)
    model = nn.Linear(512, 512).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 256, 512),), dynamic_shapes=({0: Dim("B", max=4)},))
    st = T.build_train_step(prog, T.MSE(), T.SGD(1e-3), params=model, amp=T.AutocastPolicy.cuda(torch.float16))
    cs = CompiledTrainStep(st, device)
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(1, 256, 512, generator=g), torch.randn(1, 256, 512, generator=g)
    _, norm, _ = cs(x.to(device), y.to(device), lr=1e-3)
    m = copy.deepcopy(model)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=False):
        F.mse_loss(m(x), y).backward()
    want = torch.sqrt(sum((p.grad.double() ** 2).sum() for p in m.parameters())).item()
    assert abs(norm.item() - want) <= 1e-2 * want, (norm.item(), want)


@pytest.mark.parametrize("device", DEVICES)
def test_a_small_error_on_every_element_is_refused_by_the_rms_bar(device, monkeypatch):
    """A fault after every region check passed: every element of an updated master weight moves by
    half its largest element bar (an offset of a wrong weight decay or learning rate). Each element
    stays within that bar, which covers the few elements a correct evaluation can land far off (an
    AdamW sign that cancels to noise), so it was accepted; the root mean square of the element errors
    is far over what the declared precision evaluations show, so it is refused (TS1480)."""
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")     # both calls run their end to end check
    step = _step(_mlp(), T.AdamW(1e-3), torch.bfloat16)
    cp = compile_program(step.program, device, "bfloat16", mixed=True)
    x, y = _batch()
    cp(_inputs(step, x, y, device))
    assert cp.verified
    k = [v.name for v in step.program.outputs].index("2.weight_new")
    b = cp.mixed_bounds[k]
    assert b["error"] <= b["bar"] / 2, b
    cp2 = compile_program(step.program, device, "bfloat16", mixed=True)

    def offset(outs):
        outs[k] = outs[k] + 0.5 * b["bar"] * outs[k].abs().max()
        return outs
    _corrupt(cp2, offset)
    with pytest.raises(ProgramMismatchError, match=r"TS1480[\s\S]*2\.weight_new[\s\S]*root mean square") as e:
        cp2(_inputs(step, x, y, device))
    assert e.value.error <= b["bar"]           # every element within the largest element bar
    assert b["rms_bar"] < b["bar"] / 4, b


def test_random_neighbour_rounding_flips_a_cancelling_sum_that_directed_rounding_keeps():
    """emulate_precision(rounding="random"): every 16 bit value to one of its two neighbours, the
    upper one with probability its distance over the spacing, the same draw on every run. A sum of
    two bfloat16 values that cancels rounds to 0 under round to nearest and toward zero alike (both
    terms move the same way), and lands on either side under independent random roundings."""
    from truestar.ir import reference as iref
    from truestar.train.amp import emulate_precision

    class Cancel(nn.Module):
        def forward(self, a, b):
            return (a.to(torch.bfloat16) + b.to(torch.bfloat16)).float()

    a = torch.full((4096,), 1.0 + 2.0 ** -9)
    b = torch.full((4096,), -(1.0 + 2.0 ** -10))
    prog = ir.import_module(Cancel(), (a, b))
    saved = iref.COMPUTE_DTYPE
    iref.COMPUTE_DTYPE = torch.float32
    try:
        near = iref.run(emulate_precision(prog), a, b)[0]
        rtz = iref.run(emulate_precision(prog, rounding="toward_zero"), a, b)[0]
        r1 = iref.run(emulate_precision(prog, rounding="random", seed=1), a, b)[0]
        r1b = iref.run(emulate_precision(prog, rounding="random", seed=1), a, b)[0]
        r2 = iref.run(emulate_precision(prog, rounding="random", seed=2), a, b)[0]
    finally:
        iref.COMPUTE_DTYPE = saved
    assert bool((near == 0).all()) and bool((rtz == 0).all())
    assert torch.equal(r1, r1b) and not torch.equal(r1, r2)            # a pure function of the seed
    step = 2.0 ** -7                                                   # bfloat16 spacing above 1
    assert set(torch.unique(r1).tolist()) == {-step, 0.0, step}         # one neighbour each way, either sign
    # unbiased: a rounds up with probability 1/4, b (away from zero) with probability 1/8
    assert abs(float((r1 > 0).double().mean()) - 0.25 * 0.875) < 0.03
    assert abs(float((r1 < 0).double().mean()) - 0.75 * 0.125) < 0.03
    with pytest.raises(ir.IRError, match="rounding"):
        emulate_precision(prog, rounding="up")
