"""The noise verdict of a float32 training step (compiler.runtime._noise_verdict): an output over its noise
bar (NOISE_FACTOR times ONE independent float32 evaluation's distance from float64) is judged by the bound
derived from the program (_derived_verdict, docs/TOLERANCE.md) before it is refused. A correct step passes;
an error planted at ten times the measured rounding is still refused (G14 2026-11-29: AdamW's second
moment of a layer norm bias, 3.36e-06 against a bar of 2.91e-06, every region within its own bound)."""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

from truestar import ir, train as T
from truestar.compiler import runtime as R
from truestar.train.compiled import CompiledTrainStep

LR = 3e-4


class _Tiny(nn.Module):
    def __init__(self, vocab=64, d=32, seq=16):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(vocab, d), nn.Embedding(seq, d)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.fc, self.proj = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.shape[1], device=idx.device))
        x = x + self.proj(F.gelu(self.fc(self.ln1(x)), approximate="tanh"))
        return self.head(self.ln2(x))


@pytest.fixture(scope="module")
def step():
    torch.manual_seed(0)
    m = _Tiny()
    toks = torch.randint(0, 64, (8, 16), generator=torch.Generator().manual_seed(1))
    prog = ir.import_module(copy.deepcopy(m).eval(), (toks[:2],), dynamic_shapes=({0: Dim("B", max=64)},))
    return T.build_train_step(prog, T.CausalLM(), T.AdamW(LR, betas=(0.9, 0.95), weight_decay=0.1), params=m), toks


def _forget_verified(KC):
    """What a new process knows about checks: nothing (every program and kernel record this process
    verified is forgotten). The loaded kernels stay: recompiling them every call kept about 0.46 GB of
    numba compiler objects per call alive for the life of the process (OVH 12-01: 4.0 GB after this
    file's 6 tests), which under four workers in one 8 GB scope ran the others out of memory."""
    from truestar import compile_cache
    KC._verified.clear()
    KC._checked_errors.clear()
    compile_cache.forget_process()       # each call builds new kernel objects: their launches start unverified


def _first_call(st, toks, monkeypatch, plant=None):
    """One checked first call; ``plant(prog, outs) -> outs`` changes the outputs the verdict sees. No
    record of an earlier call in this process or on disk may stand in for the check."""
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(pytest.importorskip("tempfile").mkdtemp(prefix="noise_")))
    _forget_verified(KC)
    if plant is not None:
        real = R.CompiledProgram._noise_verdict

        def verdict(self, inputs, outs, rt, dev):
            return real(self, inputs, plant(self.program, list(outs)), rt, dev)
        monkeypatch.setattr(R.CompiledProgram, "_noise_verdict", verdict)
    cs = CompiledTrainStep(st, "cpu", "float32")
    cs(toks, toks, lr=LR)
    return cs


def _tighten(monkeypatch):
    """A noise bar far under a correct kernel's error: every output with rounding error misses it."""
    monkeypatch.setattr(R, "NOISE_FACTOR", 1e-3)
    monkeypatch.setattr(R, "NOISE_FLOOR", 1e-12)


def test_misses_of_a_correct_step_are_judged_by_the_derived_bound(step, monkeypatch):
    st, toks = step
    _tighten(monkeypatch)
    cs = _first_call(st, toks, monkeypatch)
    noise = [d for d in cs.cp.derived_accepts if "noise_bar" in d]
    assert noise, "no output went to the derived bound"
    assert all(d["worst_ratio"] <= 1.0 for d in noise)
    # never silent: each one is named in the verdict and in the noise report, with its ratio to the bar
    for d in noise:
        assert d["verdict"].startswith(f"%{d['output']}: accepted by derived bound (")
        assert "x of noise bar" in d["verdict"] and d["of_noise_bar"] > 1.0
        row = next(r for r in cs.cp.noise_bounds if r["output"] == d["output"])
        assert row["accepted"] == d["verdict"]


def _second_moment(prog):
    names = [v.name for v in prog.outputs]
    return next(i for i, n in enumerate(names) if n.startswith("fc.weight") and "exp_avg_sq" in n)   # 2048 elements


@pytest.mark.parametrize("times", [100.0, 1000.0])
def test_an_error_at_real_bug_size_is_still_refused(step, monkeypatch, times):
    """Measured on OVH 11-29: this output's error is 5.1e-07 and its noise bar 7.0e-06, about 14x, so
    a lean of 10x its rounding passed before this change as it does after; 100x (5.1e-05) is over both
    the noise bar and the derived bound (1.8e-05) and is refused."""
    st, toks = step
    clean = _first_call(st, toks, monkeypatch)
    i = _second_moment(clean.cp.program)
    name = clean.cp.program.outputs[i].name
    measured = max(next(r["error"] for r in clean.cp.noise_bounds if r["output"] == name), 2.0 ** -24)

    def plant(prog, outs):
        outs[i] = outs[i] * (1.0 + times * measured)    # every element leans by that many times the rounding
        return outs
    with pytest.raises(R.ProgramMismatchError, match="derived from the program"):
        _first_call(st, toks, monkeypatch, plant)


def _gap(step, monkeypatch):
    """This run's own gap for a lean of every element of the second moment, in units of its measured
    rounding: the noise bar ends at ``t_noise`` (the noise verdict's own measure against its bar) and
    the derived bound at ``t_derived`` (the derivation of that very call, checked again). Both depend
    on the machine's rounding (OVH: about 13.8x and between 15x and 16x; the G14 differs), so the
    plants are placed from them, never at a fixed multiple."""
    from truestar import tolerance as TL
    st, toks = step
    clean = _first_call(st, toks, monkeypatch)
    prog = clean.cp.program
    i = _second_moment(prog)
    name = prog.outputs[i].name
    row = next(r for r in clean.cp.noise_bounds if r["output"] == name)
    measured, bar = max(row["error"], 2.0 ** -24), row["bar"]
    held = {}
    real_derive, real_verdict = TL.derive, R.CompiledProgram._noise_verdict

    def derive(*a, **k):
        held["tol"] = real_derive(*a, **k)
        return held["tol"]

    def verdict(self, inputs, outs, rt, dev):
        held["outs"] = [o.detach().clone() for o in outs]
        return real_verdict(self, inputs, outs, rt, dev)
    with monkeypatch.context() as mp:
        mp.setattr(TL, "derive", derive)
        mp.setattr(R.CompiledProgram, "_noise_verdict", verdict)
        _tighten(mp)
        _first_call(st, toks, mp)      # every miss goes to the derivation, which is captured
    tol, outs = held["tol"], held["outs"]
    fl = [k for k, v in enumerate(prog.outputs) if v.type.dtype.is_floating_point]
    k = fl.index(i)
    ref = tol.reference[k]
    others = [outs[j] for j in fl]

    def over_noise(t):
        return R._compare(name, outs[i] * (1.0 + t * measured), ref, bar).error > bar

    def over_derived(t):
        got = list(others)
        got[k] = outs[i] * (1.0 + t * measured)
        return not tol.check(tuple(got), explain=False).outputs[k].ok

    def first(pred, hi=1.0):
        while not pred(hi):
            hi *= 2.0
        lo = 0.0
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if pred(mid) else (mid, hi)
        return hi
    return st, toks, i, name, measured, first(over_noise), first(over_derived)


def _plant(i, times, measured):
    def plant(prog, outs):
        outs[i] = outs[i] * (1.0 + times * measured)
        return outs
    return plant


def test_a_lean_between_the_noise_bar_and_the_derived_bound_is_accepted_and_named(step, monkeypatch):
    """The gap the derived bound opens, pinned on this machine. Where there is one (OVH 11-29: the noise
    bar ends at about 13.8x the rounding, the derived bound between 15x and 16x), its midpoint passes and
    the verdict names it. Where there is none (the G14 11-29: both end between 11.9x and 11.95x, the
    derived RMS limit reaching 2 where the error reaches the noise bar), the derived bound opens nothing:
    1% under both limits passes on the noise bar alone, 1% over both is refused."""
    st, toks, i, name, measured, t_noise, t_derived = _gap(step, monkeypatch)
    # Since the exchangeable chunk model of tolerance._partial_sum_sigma (12-01) the derived bound of a float32
    # step can sit UNDER the noise bar (OVH: 6.5x against 13.1x the rounding): then it opens no gap and the noise
    # bar alone decides, as on the G14 before.
    if t_derived > t_noise * 1.001:
        cs = _first_call(st, toks, monkeypatch, _plant(i, (t_noise + t_derived) / 2, measured))
        got = [d for d in cs.cp.derived_accepts if d["output"] == name and "noise_bar" in d]
        assert got, f"{name} did not go to the derived bound (gap {t_noise:.4g}x to {t_derived:.4g}x)"
        assert got[0]["of_noise_bar"] > 1.0 and got[0]["worst_ratio"] <= 1.0
        assert got[0]["verdict"].startswith(f"%{name}: accepted by derived bound (")
        return
    cs = _first_call(st, toks, monkeypatch, _plant(i, 0.99 * min(t_noise, t_derived), measured))
    assert not [d for d in cs.cp.derived_accepts if d["output"] == name], "under the noise bar: no derived accept"
    with pytest.raises(R.ProgramMismatchError):
        _first_call(st, toks, monkeypatch, _plant(i, 1.01 * max(t_noise, t_derived), measured))


@pytest.mark.parametrize("over", [1.5, 3.0])
def test_a_lean_above_the_derived_bound_is_refused(step, monkeypatch, over):
    """1.5x and 3x this machine's derived limit for a lean of every element: refused, naming the
    derived bound; where the derived limit is under the noise bar, 1.5x and 3x the noise bar are refused."""
    st, toks, i, name, measured, t_noise, t_derived = _gap(step, monkeypatch)
    if t_derived > t_noise * 1.001:
        with pytest.raises(R.ProgramMismatchError, match="derived from the program"):
            _first_call(st, toks, monkeypatch, _plant(i, over * t_derived, measured))
    else:       # the derived bound opens no gap over the noise bar: over both limits is refused
        with pytest.raises(R.ProgramMismatchError):
            _first_call(st, toks, monkeypatch, _plant(i, over * t_noise, measured))
