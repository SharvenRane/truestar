"""The CPU optimizer update as one loop nest: an AdamW update's new param and both new moments are
one numba kernel that reads p, g, m and v once and writes p, m and v once (kernel/cpu_backend.py
emit_fused, compiler/lower.py multi_output_on), with the bits of one kernel per stored value
(TRUESTAR_MULTI_OUTPUT=0) on edge values: weight decay, the bias correction at step 1 and later,
zeros, huge, tiny and subnormal values, NaN and infinities in the param, the moments and the
gradient."""

from __future__ import annotations

import dataclasses
import importlib.util

import numpy as np
import pytest
import torch

import truestar
from truestar import Tensor, nn, optim
from truestar.compiler import CompiledExecutor
from truestar.compiler import runtime as R

pytestmark = pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="needs numba")

IN, OUT, B = 40, 12, 6
NET = nn.Sequential(nn.Linear(IN, OUT))


@truestar.native
def _loss(p: NET.spec, x: Tensor["B", IN], y: Tensor["B", OUT]) -> Tensor[()]:
    return nn.mse(NET(p, x), y)


INF, NAN = float("inf"), float("nan")


def _batch(seed: int):
    """Columns of x that give the weight gradient a zero, a subnormal, a huge and an infinite
    column; their weight columns are zero, so the forward stays finite."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, IN, generator=g)
    y = torch.randn(B, OUT, generator=g) * 50.0
    x[:, 0] = 0.0
    x[:, 1] = 1e-44
    x[:, 2] = 1e-30
    x[:, 3] = 1e30
    x[:, 4] = 3e38
    x[:, 5] = -3e38
    return x, y


def _start(step: int):
    """A state with edge values in the param and in both moments, at update number step + 1."""
    params = NET.init(seed=0)
    w, b = params["0"]["w"].clone(), params["0"]["b"].clone()
    w[:, :6] = 0.0
    # in the column x keeps at zero: a huge or subnormal weight stays out of the forward, an
    # infinite or NaN one makes its output row (and so its gradient row) NaN
    w[0, 0], w[1, 0], w[2, 0], w[3, 0], w[4, 0] = 3e38, -1e-45, INF, NAN, 1e-40
    b[0], b[1], b[2] = -0.0, 1e-40, 3e38
    params = {"0": {"w": w, "b": b}}
    m = {"0": {"w": torch.zeros_like(w), "b": torch.zeros_like(b)}}
    v = {"0": {"w": torch.zeros_like(w), "b": torch.zeros_like(b)}}
    if step:
        g = torch.Generator().manual_seed(9)
        for d in (m, v):
            for k in ("w", "b"):
                d["0"][k] = torch.randn(d["0"][k].shape, generator=g) * 1e-3
        for k in ("w", "b"):
            v["0"][k] = v["0"][k].abs()
        m["0"]["w"][4, 20], m["0"]["w"][5, 21], m["0"]["w"][6, 22] = NAN, -INF, 1e-45
        v["0"]["w"][4, 23], v["0"]["w"][5, 24], v["0"]["w"][6, 25], v["0"]["w"][7, 26] = INF, NAN, 0.0, 1e-45
        m["0"]["b"][3], v["0"]["b"][4], v["0"]["b"][5] = INF, 0.0, NAN
    return params, {"m": m, "v": v}, step


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().numpy().tobytes()


def _run(monkeypatch, multi, tile="1", checked=False):
    """The bits of every output of the compiled step (loss, norm, flag, new params, new moments)
    from edge value states at update 1 and 7, and of three chained ordinary steps. ``checked``:
    the first call is checked against float64 as by default (its kernels then take their lean
    launches), the edge value states run after it on the unchecked calls."""
    if multi is None:
        monkeypatch.delenv("TRUESTAR_MULTI_OUTPUT", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_MULTI_OUTPUT", multi)
    monkeypatch.setenv("TRUESTAR_CPU_TILE", tile)
    # the first call check refuses a float32 overflow that float64 does not have: these steps
    # overflow on purpose, the bits are compared between the two compiled forms instead
    if checked:
        monkeypatch.delenv("TRUESTAR_VERIFY", raising=False)
        ex = CompiledExecutor("cpu", "float32")
    else:
        monkeypatch.setenv("TRUESTAR_VERIFY", "0")
        ex = CompiledExecutor("cpu", "float32", verify="off")
    step = truestar.train_step(_loss, optim.AdamW(lr=1e-3, weight_decay=0.01), executor=ex)
    out = []
    g = torch.Generator().manual_seed(5)
    ts = step.init(NET.init(seed=1))
    for k in range(3):
        x, y = torch.randn(B, IN, generator=g), torch.randn(B, OUT, generator=g)
        ts, _ = step(ts, x, y)
        out.append([_bits(ts.params["0"][n]) for n in ("w", "b")]
                   + [_bits(ts.opt[s]["0"][n]) for s in ("m", "v") for n in ("w", "b")])
    for first, seed in ((0, 0), (6, 1), (6, 2)):
        params, opt, n = _start(first)
        ts = dataclasses.replace(step.init(params), opt=opt, step=n)
        # the compiled program itself: the step object refuses to apply a non finite step (TS763)
        outs = step._run(step._inputs(ts, _batch(seed), {}))
        out.append([_bits(o) for o in outs])
    return out, ex.last, step.program


def _multi(cp):
    return [s for _, s in cp.plan.all_steps() if isinstance(s, R.MultiKernelStep)]


def test_adamw_update_is_one_loop_nest_per_param_on_the_cpu(monkeypatch):
    _, cp, _ = _run(monkeypatch, None)
    multi = _multi(cp)
    assert len(multi) == 2, [s.name for _, s in cp.plan.all_steps()]
    for s in multi:
        assert len(s.outs) == 3
        src = s.ck.art.source
        body = src[src.index("def kern("):]
        # one parallel loop for the three outputs, every output stored once per element
        assert body.count("numba.prange(") == 1, body
        for o in s.ck.ck.outputs:
            assert body.count(f" {o.name}[") + body.count(f" {o.name}_bits[") == 1, (o.name, body)
        if len(s.ck.ck.outputs[0].axes) == 2:
            # the matrix: through the integer views, without a branch per element
            assert body.count("_f32bits(") == 3 and " if " not in body, body


def test_fused_update_has_the_bits_of_one_kernel_per_value(monkeypatch):
    fused, cp, prog = _run(monkeypatch, None)
    plain, cp0, _ = _run(monkeypatch, "0")
    assert _multi(cp) and not _multi(cp0)
    assert len(fused) == len(plain) == 6
    for k, (a, b) in enumerate(zip(fused, plain)):
        for j, (x, y) in enumerate(zip(a, b)):
            assert x == y, (k, j)
    # the edge values reached the update: NaN, infinities, zeros, subnormal and finite values in
    # the new params and moments of the edge value steps
    sub = 0
    for case in fused[3:]:
        vals = np.concatenate([np.frombuffer(x, dtype=np.float32) for x, o in zip(case, prog.outputs)
                               if o.type.shape])
        assert np.isnan(vals).any() and np.isinf(vals).any() and (vals == 0).any()
        assert np.isfinite(vals).sum() > vals.size // 2
        sub += int(((vals != 0) & (np.abs(vals) < np.finfo(np.float32).tiny)).sum())
    assert sub > 0


def test_fused_update_matches_the_old_loop_nests(monkeypatch):
    """TRUESTAR_CPU_TILE=0 (the plain loop nests, one kernel per value): the same numbers and NaN
    at the same places (the old loop nests store a NaN with its own sign and payload)."""
    fused, _, prog = _run(monkeypatch, None)
    old, cp, _ = _run(monkeypatch, None, tile="0")
    assert not _multi(cp)
    for a, b in zip(fused, old):
        for x, y in zip(a, b):
            if len(x) % 4:
                assert x == y       # the non finite flag
                continue
            fx, fy = np.frombuffer(x, dtype=np.float32), np.frombuffer(y, dtype=np.float32)
            nan = np.isnan(fx)
            assert (nan == np.isnan(fy)).all()
            assert (fx[~nan].view(np.int32) == fy[~nan].view(np.int32)).all()


def test_fused_update_replays_on_a_cpu_tape_with_the_same_bits(monkeypatch):
    """A training step whose AdamW update is one kernel with several outputs (MultiKernelStep)
    takes a CPU tape (compiler/cpu_tape.py): the calls after the one that made it replay the tape,
    and every output of every call (the chained steps and the edge value states: NaN, infinities,
    -0, subnormal and huge values) has the bits of the ordinary loop (TRUESTAR_CPU_TAPE=0)."""
    from truestar.compiler import cpu_tape as CT
    replays = []
    real = CT.run

    def counted(tape, plan, env, rt):
        replays.append(tape)
        return real(tape, plan, env, rt)

    monkeypatch.setattr(CT, "run", counted)
    monkeypatch.setenv("TRUESTAR_CPU_TAPE", "1")
    taped, cp, _ = _run(monkeypatch, None, checked=True)
    assert _multi(cp)
    assert CT.plan_reason(cp.plan) is None
    assert not cp.plan.tape_refusals, cp.plan.tape_refusals
    tapes = [t for t in cp.plan._tapes.values() if isinstance(t, CT.Tape)]
    assert len(tapes) == 1
    ops = tapes[0].ops
    # each fused update launches its numba kernel straight from the tape (op 7), the scalar
    # kernels of the bias correction too (op 1), none through Step.run
    assert sum(op[0] == 7 for op in ops) == len(_multi(cp)), [op[0] for op in ops]
    assert not [op[1].name for op in ops if op[0] == 0 and isinstance(op[1], R.MultiKernelStep)]
    lean = {op[5] for op in ops if op[0] == 1}
    scalar = [st.name for st in cp.plan.steps if type(st) is R.KernelStep and st.scalar and st.scalar_ins
              and st.true_slot is None]
    assert scalar and all(st.out in lean for st in cp.plan.steps if st.name in scalar), scalar
    assert len(replays) >= 3
    monkeypatch.setenv("TRUESTAR_CPU_TAPE", "0")
    plain, cp0, _ = _run(monkeypatch, None, checked=True)
    assert cp0.plan._tapes is False
    assert len(taped) == len(plain) == 6
    for k, (a, b) in enumerate(zip(taped, plain)):
        for j, (x, y) in enumerate(zip(a, b)):
            assert x == y, (k, j)
