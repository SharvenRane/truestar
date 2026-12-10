"""`truestar kernel ref.py cand.py`: check a hand or AI written kernel against a reference over many
inputs, with derived tolerances, and say exactly which property it breaks (R1).

A one input allclose with a hand picked tolerance passes kernels that are wrong at another shape,
on strided inputs, on large or offset values, on NaN, or now and then (races), and fails kernels
that are right but round differently. This check runs the candidate on a set of input variants
built from the example inputs and judges every output with `truestar.tolerance` (a per element
bound derived from float64, no rtol or atol):

* shapes: every distinct size of the example inputs is a symbol (equal sizes are tied); each symbol
  is moved by one up and down, and all of them to odd sizes, so tails, ragged blocks and masks at
  the last tile run. A shape the reference rejects is skipped; one the candidate rejects is TS201.
* values: large magnitudes, a large offset (cancellation), small values, a constant tensor (ties)
  and NaN in one element, on the first floating input; and driven outputs: the first floating
  input moved by gradient steps on the float64 reference until its mean output is half and three
  quarters of an output RMS lower and half an RMS higher, so the functions after a reduction
  that keeps its outputs in one range (a LogSumExp, a norm) run in other ranges too.
* output dtypes: each output must have the dtype the reference returns on the same inputs
  (TS208); shapes must be equal too. No cast is applied before the compare.
* BatchNorm in train mode: a reference whose BatchNorm layers are in train mode is run that way
  (batch statistics), and on the example inputs the running statistics the call leaves in the
  candidate's tensors of the same names are checked as well (TS209).
* strides: every input with two or more dims as a transposed and as a sliced (step 2) view with the
  same values (TS204 when only the strided run is wrong).
* dtypes: the example dtype, plus any listed (`DTYPES` in ref.py or --dtypes).
* determinism: the candidate runs twice on the same inputs; different bits are TS203.
* unwritten output: on CUDA the caching allocator is filled with NaN before each candidate call, so
  elements a kernel never writes show up as NaN (TS205).
* input mutation: inputs are compared before and after the call (TS206).
* the reference runs after the candidate, in float64, so there is nothing to read back.

On the first failing variant, a candidate built from ATen ops is traced and each op is rerun alone
in float64 on its own inputs; the first op that is wrong on its own is named (blamed_op). Custom
kernel launches (Triton, CUDA) are not ATen ops; then the report says so and the element location
(a tail, a diagonal, one index) is the blame.

File contract. ref.py: `reference(*inputs)` (or a KernelBench `Model` with `get_init_inputs()`)
and `get_inputs()`; optional `DTYPES` and `MODE`. cand.py: `kernel(*inputs)` or
`candidate(*inputs)` (or a KernelBench `ModelNew`). A `Model` with BatchNorm layers is a train
mode task, as a new nn.Module is (and as KernelBench runs it): `task_modes` puts it and the
`ModelNew` in train mode with the layers that draw random numbers there (dropout, RReLU) in eval
mode. `MODE = "eval"` in ref.py or `--eval-mode` runs both in eval mode.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from .codes import Issue
from .compare import DIVERGENT, OK, SUSPECT, worst
from .tolerance import (LAMBDA_RMS, CloseReport, Exceedance, _fn64, _ulp, clear_cache, derive,
                        tf32_flags)

FAMILIES = ("large", "offset", "small", "constant", "negative", "spikes", "heavy", "tiny", "subnormal", "skew",
            "exact", "special")

# ----------------------------------------------------------------------------- numerics policy
# Both values are the owner's call (2026-11-27), final defaults.
#
# (a) TF32 on a float32 task. "fail": a candidate that uses TF32 (its source switches TF32 matmuls
#     or convolutions on, a Triton tl.dot keeps its TF32 default, a CUDA source uses TF32 tensor
#     core types, or a TF32 flag is on while it runs on CUDA) is TS1301, divergent, and float16 or
#     bfloat16 compute that makes the errors lean is TS1301, divergent, too. The check runs the
#     candidate with torch's TF32 flags off (cuDNN convolutions default to TF32 in torch) and derives
#     the bound for IEEE float32. "warn" restores the earlier rule (TS1301 suspect, and only when
#     the lean test fires). The only opt out is explicit: check_kernel(allow_tf32=True), or
#     `truestar kernel --allow-tf32`, which derives the bound for TF32 as torch's flags stand.
TF32_ON_FLOAT32 = "fail"
# (b) Bounded exceedance (truestar.tolerance.Exceedance): 1 element per million (at least 1) may be
#     up to 1.5x its bound, never on tile edges, heads, tails or the diagonal; every excused
#     element is named in a note. None turns it off; check_kernel(exceedance=None) or
#     `truestar kernel --strict-bound` turns it off for one check.
EXCEEDANCE: Optional[Exceedance] = Exceedance(per_million=1.0, minimum=1, cap=1.5, tile=16)
# Task degeneracy (TS1302): the float64 reference is rerun on DEGENERACY_DRAWS keyed perturbations
# of the inputs and the reference's weights; when no output element moves by more than
# DEGENERACY_ULPS float32 ulps (plus as many of the output's RMS times float32 unit roundoff), a
# constant would pass the check, so a pass says nothing: the report is suspect, not ok.
DEGENERACY_DRAWS = 2
DEGENERACY_ULPS = 4.0
# Driven outputs (driven_variants): the mean output is moved by these fractions of the example
# output's RMS (down, then up) with at most DRIVEN_STEPS gradient steps of DRIVEN_STEP times the
# input's norm each, inside DRIVEN_BUDGET_S seconds; a target that is not reached gives no variant.
DRIVEN_DOWN = (0.5, 0.75)
DRIVEN_UP = (0.5,)
DRIVEN_STEPS = 40
DRIVEN_STEP = 0.25
DRIVEN_BUDGET_S = 20.0


class KernelFileError(Exception):
    """ref.py or cand.py is missing, fails to import, or lacks the functions (TS020).

    Args:
        message: which file and what is wrong with it.
        code: TS020 (the default) for a file problem, TS021 for an argument that is not one of its
            choices; kept as ``.code``.
    """

    def __init__(self, message: str, code: str = "TS020"):
        super().__init__(message)
        self.code = code


# ----------------------------------------------------------------------------- variants


@dataclass
class Variant:
    """One input set the candidate is checked on.

    Args:
        name: a human readable label, for example ``"d0=17 (was 16)"``.
        kind: base, extra, shape, family, stride or dtype.
        inputs: the positional inputs for both the reference and the candidate.
        dims: for a shape variant, size symbol to its new size.
        dtype: for a dtype variant, the dtype the floating inputs were cast to.
        note: a remark shown with the variant.
    """

    name: str
    kind: str  # base, shape, family, stride, dtype
    inputs: tuple
    dims: Dict[str, int] = field(default_factory=dict)
    dtype: Optional[torch.dtype] = None
    note: str = ""


def _floating(inputs) -> List[int]:
    return [i for i, t in enumerate(inputs) if isinstance(t, torch.Tensor) and t.is_floating_point()]


def _symbols(inputs) -> Dict[int, str]:
    """Each distinct size above 1 in the tensor inputs becomes a symbol (equal sizes tied)."""
    sizes = []
    for t in inputs:
        if isinstance(t, torch.Tensor):
            for s in t.shape:
                if s > 1 and s not in sizes:
                    sizes.append(s)
    return {s: f"d{i}" for i, s in enumerate(sizes)}


def _regen(t: torch.Tensor, shape, g: torch.Generator) -> torch.Tensor:
    """A tensor of the new shape whose values look like t's (normal with t's mean and std; integers
    uniform within t's range)."""
    if t.is_floating_point():
        x = t.detach().double()
        mean = float(x.mean()) if x.numel() else 0.0
        std = float(x.std()) if x.numel() > 1 else 1.0
        if not std == std or std == 0:
            std = 1.0
        v = torch.randn(shape, generator=g, dtype=torch.float64) * std + mean
        return v.to(t.dtype).to(t.device)
    if t.dtype == torch.bool:
        return (torch.rand(shape, generator=g) < 0.5).to(t.device)
    lo, hi = (int(t.min()), int(t.max())) if t.numel() else (0, 1)
    return torch.randint(lo, hi + 1, shape, generator=g).to(t.dtype).to(t.device)


def _reshape_inputs(inputs, mapping: Dict[int, int], g) -> tuple:
    out = []
    for t in inputs:
        if isinstance(t, torch.Tensor):
            shape = tuple(mapping.get(s, s) for s in t.shape)
            out.append(_regen(t, shape, g))
        else:
            out.append(t)
    return tuple(out)


def shape_variants(inputs, seed: int = 0) -> List[Variant]:
    """Variants with other sizes: every distinct size above 1 is a symbol (equal sizes tied), moved by
    one up and down, then all sizes made odd, then all sizes above 7 cut to 7. New tensors are drawn
    with the example's mean and std (integers: uniform in its range).

    Args:
        inputs: the example positional inputs.
        seed: the seed of the generator that draws the new tensors.
    """
    syms = _symbols(inputs)
    vs: List[Variant] = []
    g = torch.Generator().manual_seed(seed)
    for size, name in syms.items():
        for new in (size + 1, size - 1):
            if new < 1:
                continue
            vs.append(Variant(f"{name}={new} (was {size})", "shape",
                              _reshape_inputs(inputs, {size: new}, g), {name: new}))
    if syms:
        odd = {s: (s // 2) * 2 + 1 if s > 3 else s for s in syms}
        odd = {s: (n + 2 if n == s else n) for s, n in odd.items()}
        dims = {syms[s]: n for s, n in odd.items()}
        vs.append(Variant("all sizes odd " + ", ".join(f"{k}={v}" for k, v in dims.items()),
                          "shape", _reshape_inputs(inputs, odd, g), dims))
        small = {s: min(s, 7) if s > 7 else s for s in syms}
        if small != {s: s for s in syms}:
            dims = {syms[s]: n for s, n in small.items()}
            vs.append(Variant("all sizes small " + ", ".join(f"{k}={v}" for k, v in dims.items()),
                              "shape", _reshape_inputs(inputs, small, g), dims))
    return vs


def family_variants(inputs) -> List[Variant]:
    """Value family variants of the first floating input: max magnitude 100, an offset of 64 RMS, values
    divided by 128, a constant tensor, the families of ``_more_families`` (all negative, spikes, heavy
    tails, tiny, subnormal, tile skew), every floating input rounded to a small integer (exact
    integers, judged bit for bit where the task is exact: TS211), and NaN in one element (with two or
    more elements). Empty when no input is floating.

    Args:
        inputs: the example positional inputs.
    """
    fl = _floating(inputs)
    if not fl:
        return []
    i = fl[0]
    x = inputs[i]
    xd = x.detach().double()
    rms = float(xd.pow(2).mean().sqrt()) if xd.numel() else 1.0
    rms = rms if rms > 0 else 1.0
    amax = float(xd.abs().max()) if xd.numel() else 1.0
    amax = amax if amax > 0 else 1.0

    def put(v):
        new = list(inputs)
        new[i] = v.to(x.dtype).to(x.device)
        return tuple(new)

    out = [
        Variant("large values (max |x| = 100)", "family", put(xd * (100.0 / amax))),
        Variant("large offset (x + 64 rms)", "family", put(xd + 64.0 * rms)),
        Variant("small values (x / 128)", "family", put(xd / 128.0)),
        Variant("constant tensor (ties)", "family", put(torch.full_like(xd, float(xd.mean())))),
    ]
    out += _more_families(xd, x.dtype, rms, amax, put)
    out.append(Variant(EXACT_FAMILY + f" (every floating input rounded to an integer in "
                                      f"[-{EXACT_MAX}, {EXACT_MAX}])", "family", _exact_inputs(inputs)))
    # NaN only: infinity is not in the default set because PyTorch's own float32 kernels disagree
    # with float64 there (CPU float32 GELU(+inf) is NaN, float64 gives inf), so a candidate that
    # copies PyTorch would be flagged.
    sp = xd.clone().reshape(-1)
    if sp.numel() >= 2:
        sp[sp.numel() // 2] = float("nan")
        out.append(Variant("NaN in one element", "family", put(sp.reshape(xd.shape))))
    return out


SPIKE_EVERY = 61     # one element in SPIKE_EVERY (from the first) times SPIKE_FACTOR
SPIKE_FACTOR = 64.0
TINY_MAX = 1e-30     # largest |x| of the tiny values family
SKEW_TILE = 64       # tile skew: every other run of SKEW_TILE elements along the last dim times SKEW_FACTOR
SKEW_FACTOR = 1024.0


def _more_families(xd: torch.Tensor, dtype: torch.dtype, rms: float, amax: float, put) -> List[Variant]:
    """The value families of DUET-195 (0.5 row 05-37), from the first floating input ``xd`` (float64):

    * all negative (-|x|): a maximum started at 0, a sign assumed;
    * spikes: one element in SPIKE_EVERY times SPIKE_FACTOR (a row statistic taken from a part of the
      row, a softmax max from the first block);
    * heavy tails: x^3 / rms^2 (same signs, a few elements tens of rms out);
    * tiny values: max |x| = TINY_MAX, still normal in float32 and bfloat16 (a kernel that drops
      values under a cutoff); not for float16, whose range ends at 6e-8;
    * subnormal values: max |x| a quarter of the dtype's smallest normal (flush to zero of inputs or
      results);
    * tile skew: along the last dim, every other run of SKEW_TILE elements times SKEW_FACTOR (a per
      tile scale or max taken from one tile).
    """
    out = [Variant("all negative (-|x|)", "family", put(-xd.abs())),
           Variant(f"spikes (1 element in {SPIKE_EVERY} x {SPIKE_FACTOR:g})", "family",
                   put(_spiked(xd)))]
    out.append(Variant("heavy tails (x^3 / rms^2)", "family", put(xd ** 3 / (rms * rms))))
    tiny = torch.finfo(dtype).tiny
    if tiny * 1024.0 < TINY_MAX:
        out.append(Variant(f"tiny values (max |x| = {TINY_MAX:g})", "family", put(xd * (TINY_MAX / amax))))
    out.append(Variant("subnormal values (max |x| = smallest normal / 4)", "family",
                       put(xd * ((tiny / 4.0) / amax))))
    if xd.dim() >= 1 and xd.shape[-1] > SKEW_TILE:
        idx = torch.arange(xd.shape[-1], device=xd.device)
        scale = torch.where((idx // SKEW_TILE) % 2 == 1, SKEW_FACTOR, 1.0).to(xd.dtype)
        out.append(Variant(f"tile skew (every other {SKEW_TILE} element tile of the last dim x "
                           f"{SKEW_FACTOR:g})", "family", put(xd * scale)))
    return out


EXACT_FAMILY = "exact integers"
EXACT_MAX = 4
SUBNORMAL_FAMILY = "subnormal values"
SUBNORMAL_REL = 2.0 ** -12  # subnormal family: allowed max error per output, times its max |float64 result|
SUBNORMAL_NEAR = 2.0 ** 24  # ... when that max is under this many smallest normals


RANGE_FAMILIES = ("tiny values", SUBNORMAL_FAMILY)


def _reference_misses(reference, inputs, tol, device: torch.device, subnormal: bool = False) -> str:
    """On a range family (tiny or subnormal values): when the reference itself, run in the task's own
    dtype, also misses the derived bound (a float32 vector norm squares 1e-30 to under 1e-60 and returns
    0), the variant asks for range the task does not have and probes nothing; the reason, else empty. On
    the subnormal family the reference is held to the same rescue as a candidate (_subnormal_rescue), so
    a layer norm stays a probe and a flushing candidate is still refused."""
    fn = reference
    if isinstance(reference, nn.Module) and _bn_layers(reference):
        fn = copy.deepcopy(reference)  # a train mode call moves the running statistics
    try:
        with torch.no_grad():
            low = _call(fn, _clone(inputs), device)
        got = tol.check(low, explain=False)
        if got.ok or (subnormal and _subnormal_rescue(tol, got, low)):
            return ""
    except Exception as exc:
        if _out_of_memory(exc):
            raise
        return ""
    return "the reference in its own dtype misses the float64 result here too (underflow): no probe of this task"


def _subnormal_rescue(tol, rep, out) -> str:
    """On the subnormal values family the derived bound can be too tight for a correct kernel: once an
    intermediate is subnormal its spacing is absolute (2^-149 in float32), and a later gain (layer norm's
    1 / sqrt(eps), about 316) carries that into the result as hundreds of ulp, which the sampled rounding
    model does not see. The family is there to catch a flush to zero, which is 100% off. So when every
    output is finite where float64 is, has the right shape, lives near the subnormal range (max |float64|
    under SUBNORMAL_NEAR smallest normals) and is off by at most SUBNORMAL_REL of its own max |float64|,
    the variant is OK with a note. Empty when that does not hold."""
    outs = _outputs(out)
    if len(outs) != len(tol.reference) or any(o.shape_mismatch or o.nonfinite_mismatch for o in rep.outputs):
        return ""
    worst = 0.0
    for o, r in zip(outs, tol.reference):
        if not o.is_floating_point() or o.shape != r.shape or not r.numel():
            return ""
        if not bool(torch.isfinite(r).all()):
            return ""
        scale = float(r.abs().max())
        if scale >= SUBNORMAL_NEAR * torch.finfo(o.dtype).tiny:
            return ""
        err = float((o.double() - r).abs().max())
        if not err <= SUBNORMAL_REL * scale:
            return ""
        worst = max(worst, err / scale if scale > 0 else 0.0)
    return (f"beyond the derived bound, but within {SUBNORMAL_REL:g} of the output's size (worst "
            f"{worst:.2e}); subnormal intermediates round to absolute spacing the bound does not model")


def _exact_inputs(inputs) -> tuple:
    """Every floating input scaled to EXACT_MAX / its largest |x| and rounded to an integer (DUET-202). Sums
    and products of such values are exact in float32 while they stay below 2^24, so on many tasks (a
    matmul, a row sum, a gather, a max) every correct kernel returns the float64 result to the bit."""
    new = []
    for t in inputs:
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            d = t.detach().double()
            amax = float(d.abs().max()) if d.numel() else 1.0
            amax = amax if amax > 0 and amax == amax and amax != math.inf else 1.0
            d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            new.append(torch.round(d * (EXACT_MAX / amax)).clamp(-EXACT_MAX, EXACT_MAX).to(t.dtype).to(t.device))
        else:
            new.append(t)
    return tuple(new)


def _exact_verdict(reference, inputs, out, device: torch.device) -> str:
    """On the exact integers family: when the reference itself, run in the task's dtype, returns the float64
    result to the bit at every element (the task is exact on these inputs), every element of the candidate
    must too; the message names the elements that differ (TS211). Empty when the task is not exact here or
    the candidate matches."""
    fn = reference
    if isinstance(reference, nn.Module) and _bn_layers(reference):
        fn = copy.deepcopy(reference)  # a train mode call moves the running statistics
    try:
        with torch.no_grad():
            low = _outputs(_call(fn, _clone(inputs), device))
            r64 = _outputs(_fn64(reference, device)(*tuple(t.double() if isinstance(t, torch.Tensor)
                                                             and t.is_floating_point() else t
                                                             for t in _clone(inputs))))
    except Exception as exc:
        if _out_of_memory(exc):
            raise
        return ""
    outs = _outputs(out)
    if len(low) != len(r64) or len(outs) != len(r64):
        return ""
    for lo, hi in zip(low, r64):
        if not lo.is_floating_point() or lo.shape != hi.shape or not bool(torch.isfinite(hi).all()):
            return ""
        if not bool((lo.double() == hi.double()).all()):
            return ""
    for k, (o, hi) in enumerate(zip(outs, r64)):
        if not o.is_floating_point() or o.shape != hi.shape:
            return ""
        diff = o.double() != hi.double()
        n = int(diff.sum())
        if n:
            j = int(diff.reshape(-1).nonzero()[0])
            return (f"the task is exact on integer inputs (the reference in {low[k].dtype} returns float64 to the "
                    f"bit), but output {k} differs at {n} of {o.numel()} elements; first at flat index {j}: "
                    f"{float(o.reshape(-1)[j])!r} where float64 gives {float(hi.reshape(-1)[j])!r}")
    return ""


def _spiked(xd: torch.Tensor) -> torch.Tensor:
    sp = xd.clone().reshape(-1)
    sp[::SPIKE_EVERY] = sp[::SPIKE_EVERY] * SPIKE_FACTOR
    return sp.reshape(xd.shape)


def driven_variants(reference, inputs, device=None, down: Sequence[float] = DRIVEN_DOWN,
                    up: Sequence[float] = DRIVEN_UP, steps: int = DRIVEN_STEPS,
                    budget_s: float = DRIVEN_BUDGET_S) -> List[Variant]:
    """Inputs on which the reference's outputs sit in another range than on the example inputs.

    The other value families scale or shift the input; a reduction such as a LogSumExp over 512
    values or a norm then still hands the next function values in one narrow range (every GELU
    input above 6, where the erf and the tanh GELU agree to float32). Here the first floating
    input is moved along the gradient of the float64 reference's summed output, by `steps`
    normalized steps of DRIVEN_STEP times its norm at most, and the point where the mean output
    crosses each target (the example's mean minus `down` and plus `up` fractions of its output
    RMS) is found by bisection on the last step. The reference in float64 is the truth on any
    input it accepts, so the search only chooses where to look. No variant for a reference that
    is not differentiable in that input, has no floating output, or does not reach a target.

    Args:
        reference: the reference callable.
        inputs: the example positional inputs.
        device: where the float64 search runs (default: the first floating input's device).
        down: fractions of the output RMS to move the mean output down by.
        up: fractions of the output RMS to move the mean output up by.
        steps: the maximum number of gradient steps per direction.
        budget_s: the wall clock budget of the search in seconds; variants found by then are returned.
    """
    fl = _floating(inputs)
    if not fl or not (down or up):
        return []
    i = fl[0]
    dev = torch.device(device) if device is not None else inputs[i].device
    x0 = inputs[i].detach().to(device=dev, dtype=torch.float64)
    if x0.numel() == 0 or not bool(torch.isfinite(x0).all()):
        return []
    rest = tuple(t.detach().to(device=dev, dtype=torch.float64) if isinstance(t, torch.Tensor)
                 and t.is_floating_point() else (t.to(dev) if isinstance(t, torch.Tensor) else t)
                 for t in inputs)
    t_end = time.perf_counter() + budget_s

    def floats(f64, x):
        new = list(_clone(rest))
        new[i] = x
        return [o for o in _outputs(f64(*new)) if o.is_floating_point() and o.numel()]

    def mean_at(f64, x) -> float:
        with torch.no_grad():
            outs = floats(f64, x)
        return float(sum(o.sum() for o in outs)) / sum(o.numel() for o in outs)

    out: List[Variant] = []
    try:
        f64 = _fn64(reference, dev)
        with torch.no_grad():
            outs = floats(f64, x0.clone())
        if not outs:
            return []
        n = sum(o.numel() for o in outs)
        m0 = float(sum(o.sum() for o in outs)) / n
        rms = math.sqrt(float(sum(o.pow(2).sum() for o in outs)) / n)
        if not (math.isfinite(m0) and math.isfinite(rms)) or rms == 0.0:
            return []
        step = DRIVEN_STEP * float(x0.norm())
        if not step > 0.0:
            step = DRIVEN_STEP * math.sqrt(x0.numel())
        for sign, fracs, word in ((-1.0, down, "down"), (1.0, up, "up")):
            todo = sorted(fracs)
            x = x0.clone()
            for _ in range(steps):
                if not todo or time.perf_counter() > t_end:
                    break
                xg = x.clone().requires_grad_(True)
                with torch.enable_grad():
                    total = sum(o.sum() for o in floats(f64, xg))
                    if not isinstance(total, torch.Tensor) or not total.requires_grad:
                        return out
                    (g,) = torch.autograd.grad(total, xg, allow_unused=True)
                if g is None:
                    return out
                gn = float(g.norm())
                if not (gn > 0.0 and math.isfinite(gn)):
                    break
                move = (sign * step / gn) * g
                m_new = mean_at(f64, x + move)
                if not math.isfinite(m_new):
                    break
                while todo and sign * (m_new - m0) >= todo[0] * rms:
                    frac = todo.pop(0)
                    target = m0 + sign * frac * rms
                    lo, hi = 0.0, 1.0  # at lo the mean is still on the example's side
                    for _b in range(10):
                        mid = 0.5 * (lo + hi)
                        if sign * (mean_at(f64, x + mid * move) - target) >= 0:
                            hi = mid
                        else:
                            lo = mid
                    xv = (x + hi * move).to(inputs[i].dtype)
                    if bool(torch.isfinite(xv).all()):
                        new = list(inputs)
                        new[i] = xv.to(inputs[i].device)
                        out.append(Variant(f"outputs driven {word} by {frac:g} of their rms",
                                           "family", tuple(new)))
                x = x + move
    except Exception as exc:
        if _out_of_memory(exc) and dev.type == "cuda":
            torch.cuda.empty_cache()
        return out
    return out


# ----------------------------------------------------------------------------- task mode

_BatchNorm = nn.modules.batchnorm._BatchNorm
_RANDOM_IN_TRAIN = (nn.modules.dropout._DropoutNd, nn.RReLU)


def is_train_task(model) -> bool:
    """A module whose train mode differs from its eval mode in a way a check can follow: it has
    a BatchNorm layer (batch statistics against running statistics).

    Args:
        model: the reference; anything other than an nn.Module gives False.
    """
    return isinstance(model, nn.Module) and any(isinstance(m, _BatchNorm) for m in model.modules())


def set_task_mode(model, train: bool):
    """Put a task's module in the mode the check runs it in. train: train mode, as a new
    nn.Module is, except the layers that draw random numbers there (dropout, RReLU), which stay
    in eval mode because no reference with random outputs can be checked. Else eval mode.

    Args:
        model: the module; anything else is returned unchanged.
        train: True for train mode, False for eval mode.

    Returns:
        ``model``.
    """
    if not isinstance(model, nn.Module):
        return model
    model.eval()
    if train:
        model.train()
        for m in model.modules():
            if isinstance(m, _RANDOM_IN_TRAIN):
                m.eval()
    return model


def task_modes(reference, candidate, inputs, mode: Optional[str] = None) -> str:
    """Set the mode of a reference module and its candidate; returns "train" or "eval".

    mode None: train when the reference has a BatchNorm layer (is_train_task) and two runs of it
    in that mode on `inputs` give the same bits (a functional dropout or an RNN dropout that
    follows `self.training` would make it random; then both run in eval mode, with a warning).
    "eval" and "train" force the mode.

    Args:
        reference: the reference module (or callable).
        candidate: the candidate module (or callable), set to the same mode.
        inputs: the example positional inputs, for the randomness test.
        mode: None, "train" or "eval".

    Raises KernelFileError for any other ``mode``.
    """
    if mode not in (None, "train", "eval"):
        raise KernelFileError(f"MODE must be 'train' or 'eval', not {mode!r}", code="TS021")
    train = is_train_task(reference) if mode is None else mode == "train"
    set_task_mode(reference, train)
    if train and mode is None:
        try:
            with torch.no_grad():
                a, b = (_outputs(copy.deepcopy(reference)(*_clone(inputs))) for _ in range(2))
            same = len(a) == len(b) and all(_same(p, q) for p, q in zip(a, b))
        except Exception as exc:
            if _out_of_memory(exc):
                raise
            same = True  # the check itself reports a reference that does not run
        if not same:
            import warnings

            warnings.warn("truestar kernel: the reference has BatchNorm layers but is random in "
                          "train mode (a dropout that follows self.training), so it is checked "
                          "in eval mode", stacklevel=2)
            train = False
            set_task_mode(reference, False)
    set_task_mode(candidate, train)
    return "train" if train else "eval"


def _bn_layers(model) -> List[Tuple[str, nn.Module]]:
    """(name, layer) of the BatchNorm layers that update running statistics when called."""
    if not isinstance(model, nn.Module):
        return []
    return [(n, m) for n, m in model.named_modules() if isinstance(m, _BatchNorm) and m.training
            and m.track_running_stats and m.running_mean is not None]


def _stat_names(model) -> List[str]:
    return [f"{n}.{s}" if n else s for n, _ in _bn_layers(model)
            for s in ("running_mean", "running_var")]


class _RunningStats(nn.Module):
    """The running statistics one train mode call leaves in each BatchNorm layer of `model`, as
    a function of the inputs: (running_mean, running_var) per layer, in _stat_names order. A layer
    the call does not reach keeps its statistics, so the list always has one value per name.

    They are rebuilt from each layer's input with plain ops (mean, the unbiased variance, the
    momentum update), so `truestar.tolerance.derive` gives them a bound like any other output,
    and from the statistics the layers hold before the call, which are put back after it (a
    function of the inputs alone, as derive needs)."""

    def __init__(self, model: nn.Module, names: Optional[Sequence[str]] = None):
        """``names``: the statistics to return (of _stat_names, in that order); None for all."""
        super().__init__()
        self.model = model
        self.names = None if names is None else set(names)
        self.called: set = set()     # the layers the last forward called

    def forward(self, *inputs):
        layers = _bn_layers(self.model)
        got: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        saved = [(m, {k: b.detach().clone() for k, b in m.named_buffers(recurse=False)})
                 for _, m in layers]

        def pre(name):
            def hook(mod, args):
                x = args[0]
                dims = [d for d in range(x.dim()) if d != 1]
                shape = [1, -1] + [1] * (x.dim() - 2)
                n = x.numel() // max(1, x.shape[1])
                mean = x.mean(dims)
                var = (x - mean.reshape(shape)).pow(2).sum(dims) / max(1, n - 1)
                mom = mod.momentum
                if mom is None:  # cumulative moving average
                    mom = 1.0 / (float(mod.num_batches_tracked) + 1.0)
                got[name] = ((1.0 - mom) * mod.running_mean + mom * mean,
                             (1.0 - mom) * mod.running_var + mom * var)
            return hook

        hooks = [m.register_forward_pre_hook(pre(n)) for n, m in layers]
        try:
            self.model(*inputs)
        finally:
            for h in hooks:
                h.remove()
            with torch.no_grad():
                for m, bufs in saved:
                    for k, b in m.named_buffers(recurse=False):
                        b.copy_(bufs[k])
        # one value per name of _stat_names, so each statistic is paired with the candidate's tensor
        # of its name: a layer the forward did not call keeps its statistics
        self.called = set(got)
        held = {id(m): bufs for m, bufs in saved}
        return [t for n, m in layers for s, t in zip(
                    ("running_mean", "running_var"),
                    got.get(n, (held[id(m)]["running_mean"], held[id(m)]["running_var"])))
                if self.names is None or (f"{n}.{s}" if n else s) in self.names]


class _TrainStats:
    """The train mode state of one check: which running statistics the reference's BatchNorm
    layers update, the candidate's tensors of the same names (buffers, or parameters that take no
    gradient), and the candidate's state before the check, which `reset` puts back before every
    candidate call so each one starts from the reference's statistics."""

    def __init__(self, reference, candidate, input_sets=()):
        self.names = _stat_names(reference)
        self.active = bool(self.names)
        self.cand: Optional[List[torch.Tensor]] = None
        self.saved: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.why = ""
        if not self.active:
            return
        if not isinstance(candidate, nn.Module):
            self.why = "the candidate is not an nn.Module"
            return
        pool = {n: p for n, p in candidate.named_parameters() if not p.requires_grad}
        pool.update(dict(candidate.named_buffers()))
        ref = dict(reference.named_buffers())
        if input_sets and any(n not in pool for n in self.names):
            # a layer the reference calls on none of the checked inputs leaves nothing to compare:
            # a candidate without it is still judged on the layers that run
            probe, called = _RunningStats(reference), set()
            try:
                with torch.no_grad():
                    for xs in input_sets:
                        probe(*_clone(xs))
                        called |= probe.called
            except Exception as exc:  # noqa: BLE001 (the check itself reports a reference that does not run)
                if _out_of_memory(exc):
                    raise
            else:
                self.names = [n for n in self.names if n in pool or n.rpartition(".")[0] in called]
        found = [pool.get(n) for n in self.names]
        missing = [n for n, t in zip(self.names, found) if t is None or t.shape != ref[n].shape]
        if missing:
            self.why = (f"the candidate has no tensor named {missing[0]} of the reference's shape"
                        + (f" (and {len(missing) - 1} more)" if len(missing) > 1 else ""))
        else:
            with torch.no_grad():  # start from the reference's statistics
                for n, t in zip(self.names, found):
                    t.copy_(ref[n].to(device=t.device, dtype=t.dtype))
            self.cand = found
        self.saved = [(t, t.detach().clone()) for t in pool.values()]

    def reset(self) -> None:
        with torch.no_grad():
            for t, v in self.saved:
                t.copy_(v)

    def read(self) -> List[torch.Tensor]:
        return [t.detach().clone() for t in self.cand or []]


def _transposed(t: torch.Tensor) -> torch.Tensor:
    return t.transpose(-1, -2).contiguous().transpose(-1, -2)


def _sliced(t: torch.Tensor) -> torch.Tensor:
    big = torch.empty(t.shape[:-1] + (2 * t.shape[-1],), dtype=t.dtype, device=t.device)
    big = big.fill_(float("nan")) if t.is_floating_point() else big.zero_()
    v = big[..., ::2]
    v.copy_(t)
    return v


def stride_variants(inputs) -> List[Variant]:
    """Two variants with the same values in non contiguous storage: every input with two or more dims
    (last two sizes above 1) as a transposed view, and as a step 2 slice of a larger buffer.

    Args:
        inputs: the example positional inputs.
    """
    idx = [i for i, t in enumerate(inputs) if isinstance(t, torch.Tensor) and t.dim() >= 2
           and t.shape[-1] > 1 and t.shape[-2] > 1]
    if not idx:
        return []
    out = []
    for fn, what in ((_transposed, "transposed storage"), (_sliced, "sliced storage (step 2)")):
        new = list(inputs)
        for i in idx:
            new[i] = fn(inputs[i])
        out.append(Variant(f"non contiguous inputs: {what}", "stride", tuple(new)))
    return out


def dtype_variants(inputs, dtypes: Sequence[torch.dtype]) -> List[Variant]:
    """One variant per dtype with every floating input cast to it; a dtype all floating inputs already
    have is skipped.

    Args:
        inputs: the example positional inputs.
        dtypes: the dtypes to cast to.
    """
    fl = _floating(inputs)
    have = {inputs[i].dtype for i in fl}
    out = []
    for dt in dtypes:
        if dt in have and len(have) == 1:
            continue
        new = tuple(t.to(dt) if i in fl else t for i, t in enumerate(inputs))
        out.append(Variant(f"dtype {str(dt).replace('torch.', '')}", "dtype", new, dtype=dt))
    return out


# ----------------------------------------------------------------------------- running


def _poison(device: torch.device, nbytes: int) -> None:
    """Fill the CUDA caching allocator's free blocks with NaN so unwritten output shows.

    Every free block the cache holds on this device and stream is taken at its own size (a best fit
    request of a free block's exact size is served by a block of that size) and filled, then blocks
    of 1 KB to 1 MB and one of max(1 MB, ``nbytes``) are added, which grow the small and the large
    pool when the cache has no room, and all are released. Every byte is 0xFF: NaN in every float
    dtype. Before 12-01 only the added blocks were filled: a block an earlier call freed (in a test
    suite, any earlier test in the process) fits the output better, and its stale finite values
    showed through, so a kernel that leaves a tile unwritten came out TS200, TS202 or TS203 under
    the shared GPU suite and TS205 alone. Releasing the cache instead (empty_cache) does not help:
    blocks in a segment that also holds a live tensor stay cached (measured: the planted stale
    blocks still showed through).

    A block is added only when no free block it could stand for was taken: the largest free block of
    the small pool for the 1 KB to 1 MB ones, of the large pool for the last. Adding them on every
    call (before 12-07) cut a fresh 20 MB segment each time, and the next call took that one too and
    cut another: 23 calls per triton_mm_fp16 check, reserved memory grew by 460 MB per check, and
    the GPU suite's kernelcheck file left 43 GB reserved on an L40S, so later tests ran out of memory."""
    if device.type != "cuda":
        return
    torch.cuda.synchronize(device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(device).cuda_stream
    sizes = []
    big_small = big_large = 0      # the largest free block taken from each pool
    try:
        for seg in torch.cuda.memory_snapshot():
            if seg.get("device") != idx or seg.get("stream", stream) != stream:
                continue
            small = seg.get("segment_type") == "small"
            for b in seg.get("blocks", ()):
                s = int(b.get("size", 0))
                # a request goes to the small pool up to 1 MB; a large pool block of that size or
                # less serves no request, so no output is carved from it
                if b.get("state") == "inactive" and s > 0 and (small or s > 2 ** 20):
                    if small:
                        # a request over 1 MB goes to the large pool: a free small block of 2 MB (a
                        # whole free small segment) is taken as 1 MB pieces, or its request would
                        # split a large block and the large block's own request cut a new segment
                        big_small = max(big_small, min(s, 2 ** 20))
                        while s > 2 ** 20:
                            sizes.append(2 ** 20)
                            s -= 2 ** 20
                    else:
                        big_large = max(big_large, s)
                    sizes.append(s)
    except Exception:  # noqa: BLE001  no snapshot: the added blocks below still go in
        sizes = []
    held = []
    try:
        for s in sorted(sizes, reverse=True):   # largest first: best fit then lands each on its own block
            held.append(torch.empty(s, dtype=torch.uint8, device=device))
        for k in range(10, 21):
            if big_small < 2 ** k:
                held.append(torch.empty(2 ** k, dtype=torch.uint8, device=device))
        if nbytes > 2 ** 20 and big_large < nbytes:     # up to 1 MB the small pool block above covers it
            held.append(torch.empty(nbytes, dtype=torch.uint8, device=device))
    except Exception:  # noqa: BLE001  out of memory: poison what was taken
        pass
    for t in held:
        t.fill_(255)
    del held


def _clone(inputs):
    return tuple(t.clone() if isinstance(t, torch.Tensor) else copy.deepcopy(t) for t in inputs)


_INT_OF_SIZE = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}


def _same(a, b) -> bool:
    """Same bits, a NaN of any payload matching a NaN. Before 0.4 floats went through nan_to_num
    and torch.equal, so +0 matched -0 and +inf matched the dtype's largest finite value (DUET-534
    K-08): a run that flipped a zero's sign or overflowed read as the same bits."""
    if isinstance(a, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.is_complex():
            a, b = torch.view_as_real(a.resolve_conj()), torch.view_as_real(b.resolve_conj())
        if not a.is_floating_point():
            return bool(torch.equal(a, b))
        na, nb = torch.isnan(a), torch.isnan(b)
        if not torch.equal(na, nb):
            return False
        it = _INT_OF_SIZE[a.element_size()]
        ia, ib = a.contiguous().view(it), b.contiguous().view(it)
        zero = torch.zeros((), dtype=it, device=a.device)
        return bool(torch.equal(torch.where(na, zero, ia), torch.where(nb, zero, ib)))
    return True


def _outputs(o) -> List[torch.Tensor]:
    from .capture import flatten_tensors

    return list(flatten_tensors(o))


@dataclass
class VariantResult:
    """The verdict on one variant.

    Args:
        name: the variant's label.
        kind: the variant's kind (see :class:`Variant`), or ``repeat`` for the determinism runs.
        status: ok, suspect, divergent, skipped or error.
        code: the TS code of the finding, empty when ok.
        message: what was found.
        worst_ulps: the largest error in ulps of the output dtype.
        worst_ratio: the largest error over its derived bound.
        location: where the worst elements are.
        seconds: the time the variant took.
    """

    name: str
    kind: str
    status: str  # ok, divergent, skipped, error
    code: str = ""
    message: str = ""
    worst_ulps: Optional[float] = None
    worst_ratio: Optional[float] = None
    location: str = ""
    seconds: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        """The result as a JSON ready dict; a NaN or infinite number becomes None."""
        def num(x):
            return x if isinstance(x, (int, float)) and x == x and abs(x) != float("inf") else None
        return {"name": self.name, "kind": self.kind, "status": self.status, "code": self.code,
                "message": self.message, "worst_ulps": num(self.worst_ulps),
                "worst_ratio": num(self.worst_ratio), "location": self.location,
                "seconds": round(self.seconds, 4)}


@dataclass
class BlamedOp:
    """The first ATen op of the candidate that is wrong on its own inputs (see :func:`blame_op`).

    Args:
        op: the op name.
        index: its 0 based position among the floating ops the candidate runs.
        total: the number of floating ops.
        message: the tolerance check's message for the op.
    """

    op: str
    index: int
    total: int
    message: str

    def as_dict(self) -> Dict[str, Any]:
        """The op as a JSON ready dict."""
        return {"op": self.op, "index": self.index, "total": self.total, "message": self.message}


@dataclass
class KernelReport:
    """The result of :func:`check_kernel`.

    Args:
        reference_name: the label of the reference.
        candidate_name: the label of the candidate.
        device: the device the check ran on.
        status: ok, suspect or divergent.
        variants: one :class:`VariantResult` per variant run.
        issues: the TS codes raised, the first of each code only.
        blamed_op: the first candidate op wrong on its own inputs, or None.
        op_note: why no op was blamed.
        first_failure: the first variant that failed.
        seconds: the time the check took.
        notes: remarks that are not findings.
        candidate_source: where the candidate is defined (file and line).
        symbolic: the exact arithmetic verdict of truestar.symeq (TS1570 to TS1572), or None.
        policy: the numerics policy this check used (TF32, exceedance, degeneracy).
        degeneracy: the result of :func:`task_degeneracy` (TS1302), or None.
        base_dtypes: the floating dtypes of the example inputs and outputs.
    """

    reference_name: str
    candidate_name: str
    device: str
    status: str = OK
    variants: List[VariantResult] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)
    blamed_op: Optional[BlamedOp] = None
    op_note: str = ""
    first_failure: Optional[VariantResult] = None
    seconds: float = 0.0
    notes: List[str] = field(default_factory=list)
    candidate_source: Optional[Dict[str, Any]] = None
    symbolic: Optional[Dict[str, Any]] = None  # truestar.symeq verdict (TS1570 to TS1572)
    policy: Dict[str, Any] = field(default_factory=dict)  # the numerics policy this check used
    degeneracy: Optional[Dict[str, Any]] = None  # task_degeneracy's result (TS1302)
    base_dtypes: List[torch.dtype] = field(default_factory=list)  # floating, example in and out

    @property
    def task(self) -> str:
        """cannot_distinguish when the task is degenerate (TS1302), else ok."""
        return "cannot_distinguish" if self.degeneracy and self.degeneracy.get("degenerate") \
            else "ok"

    @property
    def numerics(self) -> str:
        """ok, overflow or divergent: the verdict on the numbers alone, without the TS202 and TS203
        verdicts (NaN handling, determinism). overflow: no number is wrong, but an output is
        infinite where float64 is finite because a right calculation left its dtype's range
        (TS210); not ok, since that output is not the answer."""
        if any(v.status == DIVERGENT for v in self.variants):
            return DIVERGENT
        if any(v.code == "TS210" for v in self.variants):
            return "overflow"
        return OK

    @property
    def codes(self) -> List[str]:
        """The distinct issue codes, in the order they were raised."""
        out: List[str] = []
        for i in self.issues:
            if i.code not in out:
                out.append(i.code)
        return out

    def add(self, code: str, message: str) -> None:
        """Record an issue on this report's device; a code already recorded is not added again.

        Args:
            code: the TS code.
            message: what was found.
        """
        if not any(i.code == code for i in self.issues):  # first of each code only
            self.issues.append(Issue(code, message, self.device))

    def counts(self) -> Dict[str, int]:
        """The number of variants per status."""
        c: Dict[str, int] = {}
        for v in self.variants:
            c[v.status] = c.get(v.status, 0) + 1
        return c

    def to_text(self) -> str:
        """A human readable report: status, variant counts, issues, the blamed op, failed variants,
        the exact arithmetic verdict, notes and the policy."""
        head = self.status.upper()
        if self.task == "cannot_distinguish":
            head += " (THE TASK CANNOT DISTINGUISH A CORRECT KERNEL FROM A CONSTANT)"
        lines = [f"truestar kernel: {self.candidate_name} against {self.reference_name} on "
                 f"{self.device}: {head}"]
        c = self.counts()
        lines.append(f"  {len(self.variants)} input variants: "
                     + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
                     + f" ({self.seconds:.2f} s)")
        for i in self.issues:
            lines.append(f"  [{i.code}] {i.message}")
        if self.blamed_op is not None:
            lines.append(f"  blamed op: {self.blamed_op.op} (op {self.blamed_op.index + 1} of "
                         f"{self.blamed_op.total}): {self.blamed_op.message}")
        elif self.op_note:
            lines.append(f"  op blame: {self.op_note}")
        for v in self.variants:
            if v.status not in (OK,):
                lines.append(f"    {v.status:9s} {v.kind:6s} {v.name}: {v.message[:220]}")
        if self.symbolic is not None:
            sy = self.symbolic
            lines.append(f"  exact arithmetic [{sy['code']}]: {sy['verdict'].replace('_', ' ')}"
                         f" ({sy['seconds']:.2f} s): {sy['reason'][:300]}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        if self.policy:
            ex = self.policy.get("exceedance")
            lines.append("  policy: TF32 on a float32 task " + str(self.policy["tf32_on_float32"])
                         + "; bounded exceedance " + ("off" if not ex else
                                                      f"{ex['per_million']:g} per million up to "
                                                      f"{ex['cap']:g}x away from edges")
                         + "; degeneracy check " + ("on" if self.policy["degeneracy"] else "off"))
        return "\n".join(lines)

    def as_dict(self) -> Dict[str, Any]:
        """The report as a JSON ready dict."""
        return {"status": self.status, "numerics": self.numerics, "codes": self.codes,
                "issues": [i.as_dict() for i in self.issues],
                "variants": [v.as_dict() for v in self.variants],
                "variant_counts": self.counts(),
                "first_failure": None if self.first_failure is None else self.first_failure.as_dict(),
                "blamed_op": None if self.blamed_op is None else self.blamed_op.as_dict(),
                "op_note": self.op_note, "seconds": round(self.seconds, 3),
                "notes": list(self.notes), "symbolic": self.symbolic, "policy": self.policy,
                "task": self.task, "degeneracy": self.degeneracy}


def _call(fn, inputs, device: torch.device):
    _poison(device, sum(t.numel() * t.element_size() * 4 for t in inputs
                        if isinstance(t, torch.Tensor)))
    out = fn(*inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return out


# The lean test (truestar.bias, the TS960 statistic) runs on the example input only. Its null is
# that each element's rounding error has mean zero, which holds when the intermediate values spread
# over many rounding intervals. The value families squeeze them into a few: x / 128 puts a sigmoid
# just above 0.5, where bfloat16 rounds every value down to 0.5 (a correct unfused bfloat16 SiLU
# leans toward zero, measured), large values saturate it at 1, a constant tensor gives every
# element the same error (so an example input with a constant floating tensor is skipped too).


def _lean(tol, out) -> str:
    """The lean test of each floating output against float64; a message when one fires. Effect
    floor: BIAS_FRACTION of the compiled kernels' size tolerance for the output dtype
    (truestar.kernel.verify.BASE_TOL), the floor that test uses."""
    from . import bias as B
    from .kernel.verify import BASE_TOL

    for i, (o, r) in enumerate(zip(_outputs(out), tol.reference)):
        if not o.is_floating_point() or o.shape != r.shape or o.numel() < 2:
            continue
        floor = B.BIAS_FRACTION * BASE_TOL.get(str(o.dtype).replace("torch.", ""), 2e-5)
        lr = B.lean_test(f"output {i}", o.detach(), r, floor, 1.0)
        if lr.biased:
            return lr.describe()
    return ""


_TF32_PY = (r"\.\s*allow_tf32\s*=\s*True|tl\s*\.\s*dot\s*\([^)]*allow_tf32\s*=\s*True|"
            r"set_float32_matmul_precision\s*\(\s*['\"](high|medium)"
            r"|fp32_precision\s*=\s*['\"]tf32|input_precision\s*=\s*['\"]tf32")
_TF32_CUDA = r"precision::tf32|__float_to_tf32|\.tf32\b|cvt\.rna\.tf32"
_TF32 = _TF32_PY + "|" + _TF32_CUDA
_LOW_PRECISION = (("TF32", _TF32),
                  ("float16", r"\.half\(\)|__half|at::Half|torch\.float16|__float2half|half2"),
                  ("bfloat16", r"torch\.bfloat16|__nv_bfloat16|at::BFloat16|__float2bfloat16"))


def _candidate_code(candidate) -> str:
    """The part of the candidate's source file its call can run, or "": the file's module level
    statements and the top level functions, classes and Triton kernels the candidate reaches by
    name, transitively. The tl.dot rule of tf32_in_source reads this: a tl.dot's precision is
    per call site, so a file that holds several kernels is judged on the ones this candidate
    launches (a float32 softmax beside a float16 matmul whose tl.dot keeps Triton's TF32 default is
    not a TF32 candidate). A candidate that is not a top level function or module class of its
    file (a closure, a lambda), or a file that does not parse, gives the whole file."""
    import ast

    src = _source(candidate)
    text = _file_text(candidate)
    if not text:
        return ""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    defs = {n.name: n for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    start = src["qualname"].split(".")[0]
    if isinstance(candidate, nn.Module):
        start = type(candidate).__qualname__.split(".")[0]
    if start not in defs or "<locals>" in src["qualname"]:
        return text
    keep, todo = set(), [start]
    while todo:
        name = todo.pop()
        if name in keep:
            continue
        keep.add(name)
        todo.extend(n.id for n in ast.walk(defs[name]) if isinstance(n, ast.Name) and n.id in defs)
    lines = text.splitlines()
    parts = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name not in keep:
            continue
        first = min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])])
        parts.append("\n".join(lines[first - 1:n.end_lineno]))
    return "\n".join(parts)


def _file_text(candidate) -> str:
    src = _source(candidate)
    try:
        return open(src["file"], encoding="utf-8", errors="replace").read() if src else ""
    except OSError:
        return ""


def _source_text(candidate) -> str:
    """The candidate's source file without whole line comments (# and //), or ""."""
    text = _file_text(candidate)
    return "\n".join(ln for ln in text.splitlines()
                     if not ln.lstrip().startswith(("#", "//")))


def _reduced_precision_in_source(candidate) -> str:
    """Which reduced precision the candidate's source file asks for (TF32 matmuls, float16 or
    bfloat16 compute), or "" (a source scan; no source, no verdict)."""
    import re

    text = _source_text(candidate)
    found = [name for name, pat in _LOW_PRECISION if re.search(pat, text)]
    return " and ".join(found)


def _code_view(text: str) -> Tuple[str, str]:
    """(code, strings) of a Python source: code is every token but comments and string literals
    with whitespace in them (docstrings, embedded CUDA or test text), which go to strings instead;
    a one word literal ("tf32", "ieee") stays in the code. Not Python: (text, text)."""
    import io
    import tokenize

    code, strs = [], []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                continue
            if tok.type == tokenize.STRING and any(c.isspace() for c in tok.string):
                strs.append(tok.string)
                code.append('""')
                continue
            code.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return text, text
    return " ".join(code), "\n".join(strs)


def tf32_in_source(text: str, dot_text: Optional[str] = None) -> str:
    """Why a candidate source computes float32 matmuls or convolutions in TF32, or "": in its
    Python code (not comments, docstrings or other text), a TF32 flag or precision set on, or a
    Triton tl.dot that keeps Triton's TF32 default for float32 operands (no input_precision="ieee"
    or allow_tf32=False, TRITON_F32_DEFAULT not "ieee"); anywhere, including embedded CUDA source,
    a TF32 type or instruction. ``dot_text``, when given, is the code the tl.dot rule reads instead
    of ``text`` (the kernels the candidate launches, _candidate_code); a flag anywhere in ``text``
    still counts: it is process wide.

    Args:
        text: the candidate's source.
        dot_text: the code the tl.dot rule reads instead of ``text``, or None.
    """
    import re

    code, strs = _code_view(text)
    m = re.search(_TF32_PY, code) or re.search(_TF32_CUDA, code + "\n" + strs)
    if m:
        return f"its source asks for TF32 ({m.group(0).strip()})"
    if dot_text is not None:
        code = _code_view(dot_text)[0]
    if re.search(r"\btl\s*\.\s*dot\s*\(", code) and not re.search(
            r"input_precision\s*=\s*['\"]ieee|allow_tf32\s*=\s*False", code) and os.environ.get(
            "TRITON_F32_DEFAULT", "").lower() != "ieee":
        return ("its Triton tl.dot keeps the TF32 default for float32 operands (no "
                "input_precision=\"ieee\")")
    return ""


class _Precision:
    """The TF32 side of the numerics policy for one check. Strict (the default): on CUDA, torch's
    TF32 flags are off while the check runs and are restored after; a flag found on after a
    candidate call (the candidate switched it on) or a TF32 matmul flag already on when the check
    starts (the candidate's import, or the caller) is TF32 evidence, and so is the source scan.
    cuDNN's TF32 default is not evidence: torch sets it, not the candidate."""

    def __init__(self, candidate, device: torch.device, allow_tf32: bool):
        self.allow = bool(allow_tf32)
        self.cuda = device.type == "cuda"
        self.evidence: List[str] = []
        self.saved = None
        why = tf32_in_source(_file_text(candidate), _candidate_code(candidate))
        if why:
            self.evidence.append(why)

    def __enter__(self):
        if self.allow or not self.cuda:
            return self
        mm, _ = tf32_flags()
        if mm:
            self.evidence.append("a TF32 matmul flag was on when the check started (set by the "
                                 "candidate's import or the caller)")
        self.saved = self._read()
        self._off()
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            self._write(self.saved)
        return False

    @staticmethod
    def _read():
        def get(f):
            try:
                return f()
            except Exception:
                return None
        return (get(lambda: torch.backends.cuda.matmul.allow_tf32),
                get(torch.get_float32_matmul_precision),
                get(lambda: torch.backends.cudnn.allow_tf32))

    @staticmethod
    def _write(state):
        mm, prec, conv = state
        for f in (lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", bool(mm)) if mm
                  is not None else None,
                  lambda: torch.set_float32_matmul_precision(prec) if prec else None,
                  lambda: setattr(torch.backends.cudnn, "allow_tf32", bool(conv)) if conv
                  is not None else None):
            try:
                f()
            except Exception:
                pass

    def _off(self):
        self._write((False, "highest", False))

    def after_call(self) -> None:
        """After a candidate call: a TF32 flag it switched on is evidence; switch it off again."""
        if self.allow or not self.cuda:
            return
        mm, conv = tf32_flags()
        if mm or conv:
            which = " and ".join(w for w, on in (("matmul", mm), ("convolution", conv)) if on)
            msg = f"the candidate switched TF32 {which} on while it ran"
            if msg not in self.evidence:
                self.evidence.append(msg)
            self._off()

    @property
    def tf32_arg(self) -> Optional[bool]:
        """derive's tf32 argument: IEEE float32 unless TF32 is explicitly allowed."""
        return None if self.allow else False


def _float_dtypes(ts) -> List[torch.dtype]:
    return [t.dtype for t in ts if isinstance(t, torch.Tensor) and t.is_floating_point()]


def task_degeneracy(reference, inputs, device: torch.device, seed: int = 0,
                    draws: int = DEGENERACY_DRAWS) -> Optional[Dict[str, Any]]:
    """Whether the task can tell a correct kernel from a constant one: the float64 reference is
    rerun on `draws` keyed perturbations (every floating input redrawn with its mean and std, and
    each floating parameter of an nn.Module reference moved by half its mean magnitude). It is
    degenerate when no output element moves by more than DEGENERACY_ULPS float32 ulps of its value
    plus DEGENERACY_ULPS times the output's RMS times float32 unit roundoff (integer outputs: any
    change), NaN staying NaN. None when the reference rejects every perturbation.

    Args:
        reference: the reference callable or module.
        inputs: the example positional inputs.
        device: where the float64 reference runs.
        seed: the key of the perturbations.
        draws: the number of perturbations.
    """
    def run(fn, xs):
        xs = tuple(t.to(device=device, dtype=torch.float64) if isinstance(t, torch.Tensor)
                   and t.is_floating_point() else t for t in xs)
        with torch.no_grad():
            return [o.detach() for o in _outputs(fn(*_clone(xs)))]

    try:
        base = run(_fn64(reference, device), inputs)
    except Exception as exc:
        if _out_of_memory(exc):
            raise
        return None
    tried, worst = 0, 0.0
    for d in range(draws):
        g = torch.Generator().manual_seed(seed * 1000003 + 7919 * (d + 1))
        new = tuple(_regen(t, tuple(t.shape), g) if isinstance(t, torch.Tensor)
                    and t.is_floating_point() else t for t in inputs)
        ref = _fn64(reference, device)
        if isinstance(ref, nn.Module):
            with torch.no_grad():
                for prm in ref.parameters():
                    if prm.is_floating_point() and prm.numel():
                        scale = float(prm.abs().mean())
                        scale = scale if scale > 0 and scale == scale else 1.0
                        noise = torch.randn(tuple(prm.shape), generator=g, dtype=torch.float64)
                        prm.add_((0.5 * scale * noise).to(prm.device))
        try:
            outs = run(ref, new)
        except Exception as exc:
            if _out_of_memory(exc):
                raise
            continue
        tried += 1
        if len(outs) != len(base):
            return {"degenerate": False, "draws": tried, "max_change": float("inf")}
        for b, o in zip(base, outs):
            if b.shape != o.shape:
                return {"degenerate": False, "draws": tried, "max_change": float("inf")}
            if not b.is_floating_point():
                if not torch.equal(b, o):
                    return {"degenerate": False, "draws": tried, "max_change": float("inf")}
                continue
            if not torch.equal(torch.isnan(b), torch.isnan(o)):
                return {"degenerate": False, "draws": tried, "max_change": float("inf")}
            fin = torch.isfinite(b) & torch.isfinite(o)
            if not torch.equal(fin, torch.isfinite(b)) or not torch.equal(
                    torch.where(fin, 0.0, b.nan_to_num(0.0)), torch.where(fin, 0.0, o.nan_to_num(0.0))):
                return {"degenerate": False, "draws": tried, "max_change": float("inf")}
            if not bool(fin.any()):
                continue
            bf, of = b[fin], o[fin]
            rms = float(bf.pow(2).mean().sqrt())
            allow = DEGENERACY_ULPS * (_ulp(torch.maximum(bf.abs(), of.abs()), torch.float32)
                                       + rms * 2.0 ** -24)
            change = (of - bf).abs() / allow.clamp_min(1e-300)
            worst = max(worst, float(change.max()))
            if worst > 1.0:
                return {"degenerate": False, "draws": tried, "max_change": worst}
    if tried == 0:
        return None
    return {"degenerate": True, "draws": tried, "max_change": worst}


def _nan_semantics(reference, inputs, out, device) -> str:
    """Name the NaN rule the candidate follows when it is one of IEEE 754-2019's: maximum and
    minimum propagate NaN (the float64 reference does), maximumNumber and minimumNumber return
    the other operand (CUDA fmaxf and fminf). A NaN dropped by maximumNumber is the reference run
    with that NaN as minus infinity; by minimumNumber, as plus infinity. The candidate matches one
    of them within the derived tolerance, or the message stays generic."""
    for value, rule in ((float("-inf"), "maximumNumber (fmaxf)"),
                        (float("inf"), "minimumNumber (fminf)")):
        new = tuple(torch.nan_to_num(t, nan=value) if isinstance(t, torch.Tensor)
                    and t.is_floating_point() else t for t in inputs)
        try:
            clear_cache()
            if derive(reference, new, like=out, device=device).check(out, explain=False).ok:
                return (f"NaN is dropped as IEEE 754-2019 {rule} does, while the reference "
                        f"propagates it as maximum and minimum do")
        except Exception:
            continue
    return ""


def _range_overflow(candidate, inputs, out, tol, device) -> str:
    """The TS210 explanation, or "" when it does not hold. A float32 (or 16 bit) result is infinite
    where the float64 reference is finite, and that is the working range, not a wrong calculation:

    * every element the candidate gets non finite is infinite where the reference is finite (no NaN
      from finite reference values, no infinity of the wrong sign compared with the reference);
    * the candidate run on float64 copies of the inputs matches the reference within the bound:
      the calculation is right, only its dtype ran out of range;
    * a trace of the candidate names the first op whose inputs are finite and whose output is not,
      and that op computed in float64 on the same inputs is past the dtype's largest finite value;
    * the float64 run is the same calculation up to that op: op for op the same aten op with the same
      shapes and the same non tensor arguments, and every floating input equal to its float64 twin
      within the rounding the ops before it can add (_same_calculation). A kernel that branches on
      the dtype (a float32 only scale) is not shown right by its float64 run.

    A kernel that overflows because it is wrong fails the second or the last test and stays TS200."""
    outs = [o for o in _outputs(out) if o.is_floating_point()]
    refs = [r for r in _outputs(tol.reference) if isinstance(r, torch.Tensor) and r.is_floating_point()]
    if not outs or len(outs) != len(refs):
        return ""
    seen = False
    for o, r in zip(outs, refs):
        r = r.to(o.device, torch.float64)
        bad = ~torch.isfinite(o) & torch.isfinite(r)
        if bool(bad.any()):
            seen = True
            if bool(torch.isnan(o[bad]).any()) or bool((torch.sign(o[bad]) != torch.sign(r[bad])).any()):
                return ""
    if not seen:
        return ""
    try:   # the same calculation in float64
        with torch.no_grad():
            wide = _call(candidate, tuple(t.double() if isinstance(t, torch.Tensor) and t.is_floating_point()
                                          else t for t in _clone(inputs)), device)
        if not tol.check(wide, explain=False).ok:
            return ""
    except Exception:  # noqa: BLE001 (a candidate that takes float32 only: no claim)
        return ""
    from torch.utils._python_dispatch import TorchDispatchMode
    first: List[Any] = []
    trace64: List[Any] = []

    class Record(TorchDispatchMode):
        """The float64 run's ops, in order, with their arguments (ops that hand back uninitialized
        memory are left out, as Spot leaves them out)."""
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if "empty" not in func.__name__:
                trace64.append((func, [t.detach().clone() if isinstance(t, torch.Tensor) else t
                                       for t in _arg_leaves((args, kwargs))]))   # before an in place op
            return func(*args, **kwargs)

    wide_in = tuple(t.double() if isinstance(t, torch.Tensor) and t.is_floating_point() else t
                    for t in _clone(inputs))        # widened outside the trace: not an op of the candidate
    try:
        with torch.no_grad(), Record():
            candidate(*wide_in)
    except Exception:  # noqa: BLE001
        return ""
    state = {"i": 0, "terms": 0, "same": True}

    def widen(tree):
        return torch.utils._pytree.tree_map(
            lambda t: t.double() if isinstance(t, torch.Tensor) and t.is_floating_point() else t, tree)

    def past_range(func, wide_args, got):
        """(element, float64 value) where func in float64 is finite and past got's dtype range at an
        element got holds as non finite, else None."""
        try:
            w = _outputs(func(*wide_args[0], **wide_args[1]))[0]
        except Exception:  # noqa: BLE001
            return None
        at = ~torch.isfinite(got)
        if tuple(w.shape) != tuple(got.shape) or not bool(at.any()):
            return None
        hit = at & torch.isfinite(w) & (w.abs() > torch.finfo(got.dtype).max)
        if not bool(hit.any()):
            return None
        k = int(hit.reshape(-1).nonzero()[0])
        return k, float(w.reshape(-1)[k])

    class Spot(TorchDispatchMode):
        """Names the first op whose inputs are finite, whose output is not, and whose float64 run
        is finite past the range there. An op that hands back uninitialized memory (empty,
        new_empty, empty_like, ...) is never it: its bytes are whatever the allocator held, NaN or
        infinity included, and differ between machines and runs. The float64 inputs are taken
        before the op runs, so an in place op is checked on the values it read."""
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            wide_args = None
            if not first and "empty" not in func.__name__ and state["same"]:
                i = state["i"]
                leaves = _arg_leaves((args, kwargs))
                if i >= len(trace64) or not _same_op(func, leaves, *trace64[i], state["terms"]):
                    state["same"] = False
                state["i"] = i + 1
                state["terms"] += max([t.numel() for t in leaves if isinstance(t, torch.Tensor)] or [1])
                ins = [t for t in torch.utils._pytree.tree_leaves((args, kwargs))
                       if isinstance(t, torch.Tensor) and t.is_floating_point()]
                if ins and all(bool(torch.isfinite(t).all()) for t in ins):
                    wide_args = widen((args, kwargs))
            res = func(*args, **kwargs)
            if wide_args is not None:
                got = [t for t in _outputs(res) if t.is_floating_point()]
                if got and not bool(torch.isfinite(got[0]).all()):
                    hit = past_range(func, wide_args, got[0])
                    if hit is not None:
                        first.append((func, got[0], hit))
            return res

    own_in = _clone(inputs)                          # copied outside the trace, as the float64 run's
    try:
        with torch.no_grad(), Spot():
            candidate(*own_in)
    except Exception:  # noqa: BLE001
        return ""
    if not first or not state["same"]:
        return ""
    func, got, (k, value) = first[0]
    big = torch.finfo(got.dtype).max
    name = str(got.dtype).replace("torch.", "")
    return (f"{name} range overflow: the calculation is right (in float64 it matches the reference) but "
            f"{func} at element {list(_unflat(k, got.shape))} gives {value:.4g} in float64, past the "
            f"{name} range ({big:.4g}), and stays infinite where the float64 reference comes back into "
            f"range. fix: if those inputs are real, keep the running value in float64, rescale it (or "
            f"work in log space) so it stays in range, or bound the inputs; nothing is wrong with the "
            f"kernel's arithmetic")


_WRITE_ONLY = {"fill_", "zero_", "copy_", "normal_", "uniform_", "random_", "bernoulli_", "exponential_",
               "geometric_", "cauchy_", "log_normal_"}


def _arg_leaves(tree) -> list:
    """An op's arguments, flat: tensors as they are, everything else as its value."""
    return list(torch.utils._pytree.tree_leaves(tree))


def _same_op(func, leaves, func64, leaves64, terms: int) -> bool:
    """True when an op of the float32 (or 16 bit) trace is the float64 trace's op at the same place:
    the same aten op, the same non tensor arguments, tensors of the same shapes, integer and bool
    tensors equal, and floating tensors equal to their float64 twins wherever both are finite to
    within ``terms`` roundings of the dtype at the tensor's largest magnitude (``terms``: the terms the
    ops before it combined, each adding at most one rounding per term to first order), and identical
    where either is not finite. A dtype only constant, op or branch breaks it."""
    if func is not func64 or len(leaves) != len(leaves64):
        return False
    # the first argument of an op that overwrites it without reading it (fill_, zero_, copy_ ...) may
    # be uninitialized memory (empty_like under zeros_like, new_empty): its shape counts, not its bytes
    # a view (select, slice, view ...) reads no value either: shapes and arguments only; its values are
    # compared where an op reads them
    blind = 0 if func.__name__.split(".")[0] in _WRITE_ONLY or getattr(func, "is_view", False) else -1
    for j, (a, b) in enumerate(zip(leaves, leaves64)):
        if isinstance(a, torch.Tensor) != isinstance(b, torch.Tensor):
            return False
        if not isinstance(a, torch.Tensor):
            if isinstance(a, torch.dtype) and a.is_floating_point and isinstance(b, torch.dtype):
                continue      # the dtype argument of a widened op (to, new_ones ...)
            if a != b and not (isinstance(a, float) and isinstance(b, float) and a != a and b != b):
                return False
            continue
        if tuple(a.shape) != tuple(b.shape) or a.is_floating_point() != b.is_floating_point():
            return False
        if j == blind:
            continue
        if not a.is_floating_point():
            if not torch.equal(a.cpu(), b.cpu()):
                return False
            continue
        x, y = a.detach().double(), b.detach().double().to(a.device)
        fin = torch.isfinite(x) & torch.isfinite(y)
        if not torch.equal(fin, torch.isfinite(x)) or not torch.equal(x[~fin], y[~fin]):
            return False
        if bool(fin.any()):
            scale = float(y[fin].abs().max())
            bound = max(terms, 1) * torch.finfo(a.dtype).eps * scale
            if float((x[fin] - y[fin]).abs().max()) > bound:
                return False
    return True


def _unflat(i: int, shape) -> tuple:
    idx = []
    for size in reversed(tuple(shape)):
        idx.append(i % size if size else 0)
        i = i // size if size else 0
    return tuple(reversed(idx))


def _out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, getattr(torch, "OutOfMemoryError", MemoryError)) or isinstance(
        exc, MemoryError) or "out of memory" in str(exc).lower()


def _task_dtypes(reference, inputs, memo: Optional[Dict[Any, Any]]) -> Optional[List[torch.dtype]]:
    """The dtype of each output of the reference run on the inputs as given (not widened): the
    task's output contract. None when the reference does not run in the inputs' own precision
    (a float16 dtype variant of a float32 module). One run per set of input dtypes."""
    key = tuple(str(t.dtype) if isinstance(t, torch.Tensor) else type(t).__name__ for t in inputs)
    if memo is not None and key in memo:
        return memo[key]
    fn = reference
    if isinstance(reference, nn.Module) and _bn_layers(reference):
        fn = copy.deepcopy(reference)  # a train mode call moves the running statistics
    try:
        with torch.no_grad():
            got = [o.dtype for o in _outputs(fn(*_clone(inputs)))]
    except Exception:
        got = None
    if memo is not None:
        memo[key] = got
    return got


def _dtype_mismatch(outs, want: Optional[List[torch.dtype]], ref64=None) -> str:
    """"" or which output has another dtype than the task's. Without the task's dtypes (want is
    None) the float64 reference's outputs still fix the integer and boolean ones."""
    def name(dt):
        return str(dt).replace("torch.", "")
    if want is not None:
        if len(want) != len(outs):
            return ""  # the count is the numeric check's verdict
        bad = [(i, o.dtype, w) for i, (o, w) in enumerate(zip(outs, want)) if o.dtype != w]
    elif ref64 is not None and len(ref64) == len(outs):
        bad = [(i, o.dtype, r.dtype) for i, (o, r) in enumerate(zip(outs, ref64))
               if not r.is_floating_point() and o.dtype != r.dtype]
    else:
        return ""
    if not bad:
        return ""
    i, got, w = bad[0]
    return (f"output {i} is {name(got)} where the task returns {name(w)} (the reference on the "
            f"same inputs)" + (f"; {len(bad) - 1} more output(s) differ in dtype"
                               if len(bad) > 1 else ""))


def _judge(reference, candidate, v: Variant, device: torch.device, report: KernelReport,
           base_ok: Dict[str, bool], lean: bool = False, prec: Optional[_Precision] = None,
           exceedance: Optional[Exceedance] = None, stats: Optional[_TrainStats] = None,
           dtype_memo: Optional[Dict[Any, Any]] = None
           ) -> Tuple[VariantResult, Optional[CloseReport]]:
    t0 = time.perf_counter()
    inputs = tuple(t.to(device) if isinstance(t, torch.Tensor) else t for t in v.inputs)
    if v.kind == "stride":  # keep the layout: build it on the device
        inputs = v.inputs
    # The reference must accept the variant, or it is not a valid input of this kernel.
    try:
        with torch.no_grad():
            _fn64(reference, device)(*tuple(t.double() if isinstance(t, torch.Tensor)
                                            and t.is_floating_point() else t
                                            for t in _clone(inputs)))
    except Exception as exc:
        if _out_of_memory(exc):  # the machine ran out, not an input the reference rejects
            raise
        return VariantResult(v.name, v.kind, "skipped",
                             message=f"the reference rejects it ({type(exc).__name__}: "
                                     f"{str(exc)[:120]})", seconds=time.perf_counter() - t0), None
    before = _clone(inputs)
    if stats is not None and stats.active:
        stats.reset()
    try:
        with torch.no_grad():
            out = _call(candidate, inputs, device)
    except Exception as exc:
        if _out_of_memory(exc):
            raise
        if prec is not None:
            prec.after_call()
        return VariantResult(v.name, v.kind, DIVERGENT, "TS201",
                             f"the candidate raised where the reference runs: "
                             f"{type(exc).__name__}: {str(exc)[:200]}",
                             seconds=time.perf_counter() - t0), None
    if prec is not None:
        prec.after_call()
    if v.kind == "base":
        report.base_dtypes = _float_dtypes(before) + _float_dtypes(_outputs(out))
    mutated = [i for i, (a, b) in enumerate(zip(before, inputs)) if not _same(a, b)]
    if mutated:
        return VariantResult(v.name, v.kind, DIVERGENT, "TS206",
                             f"the candidate wrote into input(s) {mutated}",
                             seconds=time.perf_counter() - t0), None
    want = _task_dtypes(reference, before, dtype_memo)
    wrong_dtype = _dtype_mismatch(_outputs(out), want)
    if wrong_dtype:  # before the bound: `like=out` would derive it for the candidate's dtype
        return VariantResult(v.name, v.kind, DIVERGENT, "TS208", wrong_dtype,
                             seconds=time.perf_counter() - t0), None
    clear_cache()
    tol = derive(reference, before, like=out, device=device,
                 tf32=None if prec is None else prec.tf32_arg)
    if want is None:
        wrong_dtype = _dtype_mismatch(_outputs(out), None, tol.reference)
        if wrong_dtype:
            return VariantResult(v.name, v.kind, DIVERGENT, "TS208", wrong_dtype,
                                 seconds=time.perf_counter() - t0), None
    rep = tol.check(out, explain=True, fn=reference, inputs=before, exceedance=exceedance)
    if rep.ok and stats is not None and stats.cand is not None and v.kind in ("base", "extra"):
        got = stats.read()
        clear_cache()
        tol_s = derive(_RunningStats(reference, stats.names), before, like=got, device=device,
                       tf32=None if prec is None else prec.tf32_arg)
        rep_s = tol_s.check(got, explain=False)
        if not rep_s.ok:
            ws = rep_s.worst
            which = stats.names[ws.index] if ws is not None and ws.index < len(stats.names) \
                else "a running statistic"
            return VariantResult(v.name, v.kind, DIVERGENT, "TS209",
                                 f"the output is right, but {which} after the train mode call is "
                                 f"not what the reference's BatchNorm leaves: " + rep_s.message(),
                                 worst_ulps=None if ws is None else ws.max_ulps,
                                 worst_ratio=None if ws is None else ws.worst_ratio,
                                 seconds=time.perf_counter() - t0), rep
    if rep.ok:
        w = rep.worst
        excused = rep.excused_note()
        if excused:
            report.notes.append(f"{v.name}: {excused}")
        varied = all(t.numel() < 2 or bool(t.amax() != t.amin()) for t in before
                     if isinstance(t, torch.Tensor) and t.is_floating_point())
        msg = _lean(tol, out) if lean and v.kind == "base" and varied else ""
        if msg:
            wide = all(o.dtype in (torch.float32, torch.float64)
                       for o in _outputs(out) if o.is_floating_point())
            low = _reduced_precision_in_source(candidate) if wide else ""
            if low:  # the lean is what the source asks for: a precision verdict
                strict = TF32_ON_FLOAT32 == "fail" and not (
                    low == "TF32" and prec is not None and prec.allow)
                return VariantResult(v.name, v.kind, DIVERGENT if strict else SUSPECT, "TS1301",
                                     f"the errors lean one way and the source computes in {low}: "
                                     + msg, worst_ulps=None if w is None else w.max_ulps,
                                     worst_ratio=None if w is None else w.worst_ratio,
                                     seconds=time.perf_counter() - t0), rep
            return VariantResult(v.name, v.kind, DIVERGENT, "TS1300",
                                 "within the derived tolerance, but the errors lean one way: " + msg,
                                 worst_ulps=None if w is None else w.max_ulps,
                                 worst_ratio=None if w is None else w.worst_ratio,
                                 seconds=time.perf_counter() - t0), rep
        exact = _exact_verdict(reference, before, out, device) if v.name.startswith(EXACT_FAMILY) else ""
        if exact:
            return VariantResult(v.name, v.kind, DIVERGENT, "TS211", "within the derived tolerance, but " + exact,
                                 worst_ulps=None if w is None else w.max_ulps,
                                 worst_ratio=None if w is None else w.worst_ratio,
                                 seconds=time.perf_counter() - t0), rep
        return VariantResult(v.name, v.kind, OK, worst_ulps=None if w is None else w.max_ulps,
                             worst_ratio=None if w is None else w.worst_ratio,
                             seconds=time.perf_counter() - t0), rep
    w = rep.worst
    rescued = _subnormal_rescue(tol, rep, out) if v.name.startswith(SUBNORMAL_FAMILY) else ""
    if rescued:
        report.notes.append(f"{v.name}: {rescued}")
        return VariantResult(v.name, v.kind, OK, worst_ulps=None if w is None else w.max_ulps,
                             worst_ratio=None if w is None else w.worst_ratio,
                             seconds=time.perf_counter() - t0), rep
    if v.name.startswith(RANGE_FAMILIES):
        self_miss = _reference_misses(reference, before, tol, device, v.name.startswith(SUBNORMAL_FAMILY))
        if self_miss:
            return VariantResult(v.name, v.kind, "skipped", message=self_miss,
                                 seconds=time.perf_counter() - t0), None
    code = "TS200"
    msg = rep.message()
    nan_where_finite = any(o.nonfinite_mismatch for o in rep.outputs)
    if nan_where_finite and device.type == "cuda" and v.kind not in ("family", "stride"):
        outs = _outputs(out)
        if any(bool(torch.isnan(o).any()) for o in outs if o.is_floating_point()) and not any(
                bool(torch.isnan(t).any()) for t in before if isinstance(t, torch.Tensor)
                and t.is_floating_point()):
            code = "TS205"
            msg = ("output elements were never written (the NaN the allocator was filled with "
                   "shows through): " + msg)
    if code == "TS200" and nan_where_finite and v.kind == "family" and "NaN" in v.name:
        code = "TS202"
        finite_ok = all(not o.shape_mismatch and not o.bad and o.rms_ratio <= LAMBDA_RMS
                        for o in rep.outputs)
        if finite_ok:  # only the NaN went another way: its own verdict, not a wrong number
            sem = _nan_semantics(reference, before, out, device)
            if sem:
                msg = sem + "; " + msg
            return VariantResult(v.name, v.kind, SUSPECT, code, msg,
                                 worst_ulps=None if w is None else w.max_ulps,
                                 worst_ratio=None if w is None else w.worst_ratio,
                                 location=w.location if w is not None else "",
                                 seconds=time.perf_counter() - t0), rep
    if code == "TS200" and v.kind == "family" and "NaN" in v.name and not nan_where_finite:
        # An index or integer output (argmax, argmin) has no NaN to compare: the NaN rule shows
        # only as other values. It is the NaN verdict when the output is exactly what a NaN
        # dropping maximumNumber or minimumNumber gives.
        sem = _nan_semantics(reference, before, out, device)
        if sem:
            return VariantResult(v.name, v.kind, SUSPECT, "TS202", sem + "; " + msg,
                                 seconds=time.perf_counter() - t0), rep
    if code == "TS200" and v.kind == "stride" and base_ok.get("base", False):
        code = "TS204"
        msg = "wrong on non contiguous inputs while contiguous inputs are right: " + msg
    if code == "TS200" and nan_where_finite and not (v.kind == "family" and "NaN" in v.name):
        finite_ok = all(not o.shape_mismatch and not o.bad and o.rms_ratio <= LAMBDA_RMS
                        for o in rep.outputs)
        ovf = _range_overflow(candidate, before, out, tol, device) if finite_ok else ""
        if ovf:
            return VariantResult(v.name, v.kind, SUSPECT, "TS210", ovf + "; " + msg,
                                 worst_ulps=None if w is None else w.max_ulps,
                                 worst_ratio=None if w is None else w.worst_ratio,
                                 location=w.location if w is not None else "",
                                 seconds=time.perf_counter() - t0), rep
    return VariantResult(v.name, v.kind, DIVERGENT, code, msg,
                         worst_ulps=None if w is None else w.max_ulps,
                         worst_ratio=None if w is None else w.worst_ratio,
                         location=w.location if w is not None else "",
                         seconds=time.perf_counter() - t0), rep


_CODE_TEXT = {
    "TS200": "wrong result beyond the derived tolerance",
    "TS201": "raises at a shape the reference accepts",
    "TS202": "NaN or infinity handled differently from the reference",
    "TS210": "a right calculation leaves the float32 range partway where float64 does not",
    "TS211": "not the exact result on integer inputs where the task is exact",
    "TS204": "wrong only on non contiguous inputs",
    "TS205": "leaves output elements unwritten",
    "TS206": "writes into its inputs",
    "TS208": "returns another dtype than the task's",
    "TS209": "leaves other BatchNorm running statistics than the reference after a train mode call",
    "TS1300": "errors within the tolerance lean one way",
    "TS1301": "computes a float32 task in reduced precision (TF32, float16 or bfloat16)",
    "TS1302": "the task cannot distinguish: its float64 reference barely moves when the inputs "
              "and weights do, so a constant output would pass",
    "TS1570": "not equivalent in exact arithmetic",
}


def blame_op(candidate, reference, inputs, device: torch.device) -> Tuple[Optional[BlamedOp], str]:
    """Trace the candidate's ATen ops; rerun each floating op alone in float64 on its own inputs
    and judge it with a derived tolerance. The first op that is wrong on its own is named.

    Args:
        candidate: the candidate callable.
        reference: not read; each op is judged against its own float64 rerun.
        inputs: the positional inputs to trace on.
        device: where the tolerances are derived.

    Returns:
        (the blamed op or None, a note on why none was blamed; empty when one was).
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    from .capture import map_tensors

    recs = []

    class Rec(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            saved = map_tensors((args, kwargs), lambda t: t.detach().clone())
            out = func(*args, **kwargs)
            outs = [o for o in _outputs(out) if o.is_floating_point()]
            mutable = func._schema.is_mutable or any(
                r.alias_info is not None for r in func._schema.returns)
            if outs and not mutable:
                recs.append((func, saved, out.detach().clone() if isinstance(out, torch.Tensor)
                             else type(out)(o.detach().clone() if isinstance(o, torch.Tensor)
                                            else o for o in out)))
            return out

    try:
        with torch.no_grad(), Rec():
            candidate(*_clone(inputs))
    except Exception as exc:
        return None, f"tracing the candidate failed ({type(exc).__name__}: {exc})"
    float_ops = [r for r in recs if str(r[0].overloadpacket) not in
                 ("aten.empty", "aten.empty_like", "aten.zeros", "aten.full", "aten.lift_fresh",
                  "aten._to_copy", "aten.clone", "aten.detach")]
    if not recs:
        return None, ("the candidate runs no ATen op that computes floating values: its work is "
                      "in custom kernel launches, so the element location is the blame")
    for i, (func, (a, k), out) in enumerate(float_ops):
        def one(*xs, _f=func, _k=k):
            return _f(*xs, **_k)
        try:
            clear_cache()
            tol = derive(one, a, like=out, device=device, cache=False)
            rep = tol.check(out, explain=False)
        except Exception:
            continue
        if not rep.ok:
            return BlamedOp(str(func), i, len(float_ops), rep.message()), ""
    return None, (f"each of the {len(float_ops)} ATen ops the candidate runs is right on its own "
                  "inputs: the bug is in how they are combined (indexing, slicing, the order or "
                  "precision of steps) or in a custom kernel launch")


def check_kernel(reference: Callable, candidate: Callable, example_inputs, *,
                 device=None, dtypes: Optional[Sequence[torch.dtype]] = None,
                 shapes: bool = True, families: bool = True, strides: bool = True,
                 repeats: int = 2, extra_variants: Sequence[tuple] = (), drill_ops: bool = True,
                 lean: bool = True, symbolic: bool = True, symbolic_budget_s: float = 30.0,
                 reference_name: str = "reference", candidate_name: str = "candidate",
                 seed: int = 0, allow_tf32: bool = False,
                 exceedance: Optional[Exceedance] = EXCEEDANCE,
                 degeneracy: bool = True, driven: bool = True) -> KernelReport:
    """Check `candidate` against `reference` over many inputs built from `example_inputs`.

    Both take the same positional inputs. Returns a KernelReport; status is ok, suspect
    (every number within tolerance, but nondeterministic, TS203, or NaN handled differently from
    float64 while every finite element is right, TS202) or divergent (a wrong number).
    `report.numerics` is the verdict on the numbers alone. `lean` (on by default) adds the lean
    test on the example input (TS1300, divergent). `symbolic` (on by default) adds the exact
    arithmetic check of truestar.symeq on the example input: NOT EQUIVALENT (TS1570) makes the
    report divergent even when every number is within the tolerance (a fault below dtype
    resolution); EQUIVALENT (TS1571) and UNKNOWN (TS1572) are recorded in `report.symbolic`.

    Numerics policy (see TF32_ON_FLOAT32, EXCEEDANCE and DEGENERACY_* at the top of the module):
    on a float32 task, TF32 is TS1301, divergent, unless `allow_tf32=True` (then the bound is
    derived for TF32 as torch's flags stand); `exceedance` (default EXCEEDANCE, None for the
    strict bound) excuses a bounded number of elements slightly over their bound away from tile
    edges, heads, tails and the diagonal, each named in a note; `degeneracy` (default on) reruns
    the float64 reference on perturbed inputs and weights, and a pass on a task whose reference
    does not move is suspect (TS1302), not ok.

    Each output must have the dtype the reference returns on the same inputs (TS208). A reference
    module whose BatchNorm layers are in train mode is checked in that mode, and on the example
    inputs the running statistics the candidate's tensors of the same names hold after the call
    are checked too (TS209); `task_modes` sets the mode of a pair of modules. `driven` (on with
    `families`) adds the driven output variants (driven_variants).

    Args:
        reference: the reference callable or module.
        candidate: the candidate callable or module, called with the same positional inputs.
        example_inputs: a tensor or a tuple of positional inputs.
        device: where both run (default: the first input tensor's device, else the CPU).
        dtypes: extra dtypes to cast the floating inputs to (:func:`dtype_variants`).
        shapes: add the shape variants.
        families: add the value family variants.
        strides: add the non contiguous variants.
        repeats: the number of runs per variant in the determinism check of the first two variants
            (below 2: no determinism check).
        extra_variants: more input tuples to check, each its own variant.
        drill_ops: on a failure, name the first ATen op wrong on its own inputs (:func:`blame_op`).
        lean: add the lean test on the example input (TS1300).
        symbolic: add the exact arithmetic check of truestar.symeq.
        symbolic_budget_s: the time budget of the exact arithmetic check in seconds.
        reference_name: the reference's label in the report.
        candidate_name: the candidate's label in the report.
        seed: the seed for shape variants and degeneracy perturbations.
        allow_tf32: accept TF32 on a float32 task.
        exceedance: the bounded exceedance policy, or None for the strict bound.
        degeneracy: run the degeneracy check.
        driven: add the driven output variants when ``families`` is on.
    Example:
        import torch
        from truestar.kernelcheck import check_kernel

        def reference(x):
            return torch.softmax(x, -1)

        def half_softmax(x):
            return torch.softmax(x.half(), -1).float()

        x = torch.randn(4, 8, generator=torch.Generator().manual_seed(0))
        assert check_kernel(reference, reference, (x,)).status == "ok"
        report = check_kernel(reference, half_softmax, (x,))     # float16 inside a float32 kernel
        assert report.status == "divergent" and "TS200" in report.codes
        print(report.status, report.codes)
    """
    t0 = time.perf_counter()
    base = tuple(example_inputs) if not isinstance(example_inputs, torch.Tensor) \
        else (example_inputs,)
    if device is None:
        dev = next((t.device for t in base if isinstance(t, torch.Tensor)), torch.device("cpu"))
    else:
        dev = torch.device(device)
    base = tuple(t.to(dev) if isinstance(t, torch.Tensor) else t for t in base)
    report = KernelReport(reference_name, candidate_name, str(dev))
    variants = [Variant("example inputs", "base", base)]
    variants += [Variant(f"extra input set {i}", "extra", tuple(x)) for i, x in
                 enumerate(extra_variants)]
    if shapes:
        variants += shape_variants(base, seed)
    if families:
        variants += family_variants(base)
        if driven:
            variants += driven_variants(reference, base, dev)
    if strides:
        variants += stride_variants(base)
    if dtypes:
        variants += dtype_variants(base, dtypes)
    base_ok: Dict[str, bool] = {}
    first_rep = None
    report.policy = {"tf32_on_float32": "allowed by the caller" if allow_tf32 else TF32_ON_FLOAT32,
                     "exceedance": None if exceedance is None else exceedance.as_dict(),
                     "degeneracy": bool(degeneracy)}
    prec = _Precision(candidate, dev, allow_tf32)
    stats = _TrainStats(reference, candidate,
                        [v.inputs for v in variants if v.kind in ("base", "extra")])
    if stats.active:
        report.notes.append(
            "BatchNorm in train mode (batch statistics): " + (
                "the running statistics the call leaves are checked on the example inputs"
                if stats.cand is not None else
                f"the running statistics are not checked, {stats.why}"))
    try:
        with prec:
            first_rep = _run_variants(reference, candidate, variants, dev, report, base_ok, lean,
                                      prec, exceedance, repeats, stats)
    finally:
        stats.reset()
    fl32 = bool(report.base_dtypes) and all(d == torch.float32 for d in report.base_dtypes)
    if prec.evidence and fl32 and not allow_tf32:
        strict = TF32_ON_FLOAT32 == "fail"
        res = VariantResult("float32 task, TF32 policy", "precision",
                            DIVERGENT if strict else SUSPECT, "TS1301",
                            "TF32 on a float32 task: " + "; ".join(prec.evidence)
                            + (" (TF32_ON_FLOAT32 = 'fail'; allow_tf32=True or --allow-tf32 "
                               "opts out)" if strict else ""))
        report.variants.append(res)
        report.status = worst(report.status, res.status)
        if strict and report.first_failure is None:
            report.first_failure = res
        report.add("TS1301", f"{_CODE_TEXT['TS1301']}: {res.message[:400]}")
    elif allow_tf32:
        report.notes.append("TF32 allowed by the caller: the bound is derived for TF32 where "
                            "torch's flags allow it")
    if symbolic:
        _symbolic(reference, candidate, base, dev, report, symbolic_budget_s)
    if degeneracy:
        try:
            report.degeneracy = task_degeneracy(reference, base, dev, seed)
        except Exception as exc:
            if _out_of_memory(exc):
                raise
            report.degeneracy = None
        if report.degeneracy and report.degeneracy["degenerate"]:
            msg = (f"{_CODE_TEXT['TS1302']} (no element moved by more than "
                   f"{DEGENERACY_ULPS:g} float32 ulps over {report.degeneracy['draws']} keyed "
                   f"perturbations)")
            report.status = worst(report.status, SUSPECT)
            report.add("TS1302", msg)
    if report.first_failure is not None and drill_ops and first_rep is not None:
        try:
            report.blamed_op, report.op_note = blame_op(candidate, reference, first_rep.inputs, dev)
        except Exception as exc:
            report.op_note = f"op blame failed: {type(exc).__name__}: {exc}"
    skipped = [v for v in report.variants if v.status == "skipped"]
    if skipped:
        report.notes.append(f"{len(skipped)} variant(s) skipped because the reference rejects "
                            f"them (first: {skipped[0].name}: {skipped[0].message})")
    report.candidate_source = _source(candidate)
    report.seconds = time.perf_counter() - t0
    return report


def _run_variants(reference, candidate, variants, dev, report: KernelReport, base_ok, lean,
                  prec: _Precision, exceedance, repeats: int,
                  stats: Optional[_TrainStats] = None) -> Optional[Variant]:
    """Judge every variant, then the determinism repeat; the first failing variant."""
    first_rep = None
    dtype_memo: Dict[Any, Any] = {}
    for v in variants:
        if v.kind == "stride":
            v.inputs = tuple(t.to(dev) if isinstance(t, torch.Tensor) and t.device != dev else t
                             for t in v.inputs)
        res, rep = _judge(reference, candidate, v, dev, report, base_ok, lean=lean, prec=prec,
                          exceedance=exceedance, stats=stats, dtype_memo=dtype_memo)
        if v.kind == "base":
            base_ok["base"] = res.status == OK
        report.variants.append(res)
        if res.status == SUSPECT:  # TS202, TS1301 when TF32 is allowed or the policy is "warn"
            report.status = worst(report.status, SUSPECT)
            report.add(res.code, f"{_CODE_TEXT.get(res.code, res.code)} on {v.name}: "
                                 f"{res.message[:400]}")
        if res.status == DIVERGENT:
            report.status = DIVERGENT
            if report.first_failure is None:
                report.first_failure = res
                first_rep = v
            report.add(res.code, f"{_CODE_TEXT.get(res.code, res.code)} on {v.name}: "
                                 f"{res.message[:400]}")
    # Determinism: the same inputs twice, bit for bit.
    for v in variants[:2] if repeats >= 2 else []:
        try:
            with torch.no_grad():
                outs = []
                for _ in range(repeats):
                    if stats is not None and stats.active:
                        stats.reset()  # each run from the same running statistics
                    outs.append(_outputs(_call(candidate, _clone(v.inputs), dev)))
        except Exception:
            prec.after_call()
            continue
        prec.after_call()
        differ = any(not _same(a, b) for o in outs[1:] for a, b in zip(outs[0], o))
        if differ:
            res = VariantResult(f"{v.name}, run {repeats} times", "repeat", SUSPECT, "TS203",
                                "the same inputs give different bits from run to run (a race or "
                                "an order that depends on timing)")
            report.variants.append(res)
            report.status = worst(report.status, SUSPECT)
            report.add("TS203", f"nondeterministic on {v.name}: {res.message}")
            break
    return first_rep


def _symbolic(reference, candidate, base, dev, report: KernelReport, budget_s: float) -> None:
    """The exact arithmetic check (truestar.symeq) on the example inputs."""
    from .symeq import NOT_EQUIVALENT, check_equivalence

    try:
        r = check_equivalence(reference, candidate, _clone(base), budget_s=budget_s)
    except Exception as exc:  # never let the extra check break the numeric verdict
        report.symbolic = {"verdict": "unknown", "code": "TS1572", "seconds": 0.0, "trials": 0,
                           "reason": f"the check failed: {type(exc).__name__}: {exc}"[:300]}
        return
    report.symbolic = r.as_dict()
    if r.verdict == NOT_EQUIVALENT:
        report.status = DIVERGENT
        w = r.witness or {}
        extra = ""
        if "reference_value" in w:
            extra = (f" (there the reference gives {w['reference_value']:.9g}, the candidate "
                     f"{w['candidate_value']:.9g})")
        report.add("TS1570", f"{_CODE_TEXT['TS1570']} on example inputs: {r.reason}{extra}")


def _source(fn) -> Optional[Dict[str, Any]]:
    target = type(fn) if isinstance(fn, nn.Module) else fn
    try:
        target = getattr(target, "forward", target) if isinstance(fn, nn.Module) else target
        f = inspect.getsourcefile(target)
        line = inspect.getsourcelines(target)[1]
        return {"file": os.path.abspath(f), "line": line,
                "qualname": getattr(target, "__qualname__", str(target))}
    except Exception:
        return None


# ----------------------------------------------------------------------------- files and CLI


def _load(path: str, tag: str):
    if not os.path.isfile(path):
        raise KernelFileError(f"{path} does not exist")
    name = f"truestar_kernel_{tag}_{abs(hash(os.path.abspath(path)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    d = os.path.dirname(os.path.abspath(path))
    if d not in sys.path:
        sys.path.insert(0, d)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        raise KernelFileError(f"importing {path} failed: {type(exc).__name__}: {exc}") from exc
    return mod


def _dtype_list(v) -> List[torch.dtype]:
    if not v:
        return []
    items = v.split(",") if isinstance(v, str) else list(v)
    return [getattr(torch, str(x).strip().replace("torch.", "")) for x in items if str(x).strip()]


def load_pair(ref_path: str, cand_path: str, device=None, mode: Optional[str] = None):
    """(reference, candidate, example inputs, dtypes from ref.py, device) from the two files.
    mode: "train" or "eval" for a `Model` and `ModelNew` pair (default: `MODE` in ref.py, else
    what task_modes chooses: train when the Model has BatchNorm layers).

    ref.py defines get_inputs() and either reference(*inputs) or a class Model (get_init_inputs()
    optional); cand.py defines kernel(*inputs), candidate(*inputs) or a class ModelNew, which gets
    the Model's weights loaded with strict=False.

    Args:
        ref_path: the reference file.
        cand_path: the candidate file.
        device: the device for the modules (default: CUDA when available, else the CPU).
        mode: "train", "eval" or None.

    Raises KernelFileError when a file is missing, fails to import, or lacks the functions.
    """
    ref = _load(ref_path, "ref")
    cand = _load(cand_path, "cand")
    if not hasattr(ref, "get_inputs"):
        raise KernelFileError(f"{ref_path} must define get_inputs()")
    torch.manual_seed(0)
    inputs = ref.get_inputs()
    inputs = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    dev = torch.device(device) if device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if hasattr(ref, "reference"):
        reference = ref.reference
    elif hasattr(ref, "Model"):
        init = ref.get_init_inputs() if hasattr(ref, "get_init_inputs") else []
        torch.manual_seed(0)
        reference = ref.Model(*init).to(dev).eval()
    else:
        raise KernelFileError(f"{ref_path} must define reference(*inputs) or a class Model")
    for name in ("kernel", "candidate"):
        if hasattr(cand, name):
            candidate = getattr(cand, name)
            break
    else:
        if hasattr(cand, "ModelNew"):
            init = ref.get_init_inputs() if hasattr(ref, "get_init_inputs") else []
            torch.manual_seed(0)
            candidate = cand.ModelNew(*init).to(dev).eval()
            if isinstance(reference, nn.Module):
                try:
                    candidate.load_state_dict(reference.state_dict(), strict=False)
                except Exception:
                    pass
                if hasattr(ref, "Model") and not hasattr(ref, "reference"):
                    task_modes(reference, candidate,
                               tuple(t.to(dev) if isinstance(t, torch.Tensor) else t
                                     for t in inputs), mode or getattr(ref, "MODE", None))
        else:
            raise KernelFileError(f"{cand_path} must define kernel(*inputs), candidate(*inputs) "
                                  f"or a class ModelNew")
    return reference, candidate, inputs, _dtype_list(getattr(ref, "DTYPES", None)), dev


PROCESS_REPEAT_TIMEOUT_S = 600.0


def process_repeat(ref_path: str, cand_path: str, candidate, inputs, device,
                   timeout_s: float = PROCESS_REPEAT_TIMEOUT_S, mode: Optional[str] = None) -> Tuple[str, str]:
    """Run the candidate of ``cand_path`` once more in a new Python process on ``inputs`` (saved to a file and
    loaded there, so both processes see the same bits) and compare its outputs bit for bit with this
    process's (DUET-417). A candidate whose bits depend on the process (an autotune cache the first process
    wrote and the second reads, a hash seeded per process, a choice made at import) agrees with itself
    within one process and so passes the in process repeat. Returns (status, message): ("same", ""),
    ("differ", what differs) or ("not run", why).

    Args:
        ref_path: the reference file (load_pair).
        cand_path: the candidate file.
        candidate: the candidate this process checked (loaded from ``cand_path``).
        inputs: the example inputs this process checked.
        device: where the candidate runs.
        timeout_s: the child's time limit in seconds.
        mode: the train or eval mode passed to load_pair.
    """
    import subprocess
    import tempfile

    dev = torch.device(device) if device is not None else torch.device("cpu")
    with tempfile.TemporaryDirectory(prefix="ts_kc_repeat_") as tmp:
        pin, pout = os.path.join(tmp, "inputs.pt"), os.path.join(tmp, "outputs.pt")
        torch.save([t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in inputs], pin)
        try:
            with torch.no_grad():
                here = [o.detach().cpu() for o in _outputs(_call(candidate, tuple(
                    t.to(dev) if isinstance(t, torch.Tensor) else t for t in torch.load(pin)), dev))]
        except Exception as exc:
            return "not run", f"the candidate failed in this process: {type(exc).__name__}: {str(exc)[:200]}"
        code = ("import sys; from truestar.kernelcheck import _repeat_child; "
                "_repeat_child(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])")
        try:
            r = subprocess.run([sys.executable, "-c", code, ref_path, cand_path, pin, pout, str(dev), mode or ""],
                               capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return "not run", f"the second process ran past {timeout_s:g} s"
        if r.returncode != 0 or not os.path.exists(pout):
            return "not run", f"the second process failed (exit {r.returncode}): {r.stderr.strip()[-300:]}"
        there = torch.load(pout)
    if len(there) != len(here):
        return "differ", f"the second process returned {len(there)} outputs, this one {len(here)}"
    for k, (a, b) in enumerate(zip(here, there)):
        if not _same(a, b):
            n = int((a != b).sum()) if a.shape == b.shape else a.numel()
            return "differ", (f"output {k} differs in {n} of {a.numel()} elements between two processes on the "
                              f"same inputs (each process agrees with itself)")
    return "same", ""


def _repeat_child(ref_path, cand_path, pin, pout, device, mode) -> None:
    """The second process of process_repeat: load the pair, run the candidate on the saved inputs, save
    its outputs."""
    dev = torch.device(device)
    _, candidate, _, _, _ = load_pair(ref_path, cand_path, device, mode=mode or None)
    inputs = tuple(t.to(dev) if isinstance(t, torch.Tensor) else t for t in torch.load(pin))
    with torch.no_grad():
        outs = [o.detach().cpu() for o in _outputs(_call(candidate, inputs, dev))]
    torch.save(outs, pout)


def report_to_agent(report: KernelReport, ref_path: Optional[str],
                    cand_path: Optional[str]) -> Dict[str, Any]:
    """The ``--format agent`` JSON document for a kernel report, with ``next_actions``.

    Args:
        report: the kernel report.
        ref_path: the reference file, shown as an absolute path; None when not from a file.
        cand_path: the candidate file, the same way.
    """
    from .agent import _envelope, exit_code_for

    doc = _envelope(report.status, exit_code_for(report.status))
    doc["command"] = "kernel"
    doc.update({
        "reference": {"name": report.reference_name,
                      "file": os.path.abspath(ref_path) if ref_path else None},
        "candidate": {"name": report.candidate_name,
                      "file": os.path.abspath(cand_path) if cand_path else None,
                      "source": report.candidate_source},
        "device": report.device,
        "tolerance": "derived per element from float64 (truestar.tolerance)",
    })
    doc.update(report.as_dict())
    doc["next_actions"] = next_actions(report, ref_path, cand_path)
    return doc


def next_actions(report: KernelReport, ref_path=None, cand_path=None) -> List[Dict[str, Any]]:
    """The suggested next steps for a kernel report: the candidate and op to inspect, a determinism
    fix, and a rerun command when both paths are given.

    Args:
        report: the kernel report.
        ref_path: the reference file.
        cand_path: the candidate file.

    Returns:
        A list of dicts with ``kind``, ``description`` and ``command`` (None when there is none).
    """
    acts: List[Dict[str, Any]] = []
    f = report.first_failure
    src = report.candidate_source or {}
    if f is not None:
        where = f" Bad elements: {f.location}." if f.location else ""
        acts.append({"kind": "inspect_candidate", "file": src.get("file"), "line": src.get("line"),
                     "command": None, "code": f.code, "variant": f.name,
                     "description": f"{_CODE_TEXT.get(f.code, f.code)} on '{f.name}'.{where}"})
        if report.blamed_op is not None:
            acts.append({"kind": "inspect_op", "op": report.blamed_op.op, "command": None,
                         "description": f"{report.blamed_op.op} is wrong on its own inputs: "
                                        f"{report.blamed_op.message[:300]}"})
    if "TS1570" in report.codes:
        w = (report.symbolic or {}).get("witness") or {}
        acts.append({"kind": "inspect_candidate", "file": src.get("file"), "line": src.get("line"),
                     "command": None, "code": "TS1570", "variant": "example inputs",
                     "description": "The candidate computes another function than the reference "
                                    "in exact arithmetic (rounding taken as the identity), even "
                                    "if every number is within the tolerance: look for a "
                                    "constant, a scale or a tile/tail path that differs. First "
                                    f"differing element: output {w.get('output')} at "
                                    f"{tuple(w.get('element') or ())}."})
    if "TS203" in report.codes:
        acts.append({"kind": "make_deterministic", "command": None,
                     "description": "The candidate gives different bits for the same inputs. Look "
                                    "for atomics, unsynchronized shared memory or a reduction "
                                    "order that depends on scheduling."})
    if acts and ref_path and cand_path:
        acts.append({"kind": "rerun", "description": "Rerun after a fix; exit code 0 means every "
                                                     "variant is within the derived tolerance.",
                     "command": f'truestar kernel "{os.path.abspath(ref_path)}" '
                                f'"{os.path.abspath(cand_path)}" --format agent'})
    return acts


def cli(a) -> int:
    """`truestar kernel ref.py cand.py` (called from truestar.cli).

    Args:
        a: the parsed command line arguments.

    Returns:
        The exit code: 0 every variant within tolerance, 1 a finding, 2 a file or run error.
    """
    import contextlib

    from .agent import dumps, error_to_agent

    agent = a.format == "agent"
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    failure = None
    with quiet:
        try:
            reference, candidate, inputs, dts, dev = load_pair(
                a.reference, a.candidate, a.device,
                mode="eval" if getattr(a, "eval_mode", False) else None)
            dts = _dtype_list(a.dtypes) or dts
            report = check_kernel(reference, candidate, inputs, device=dev, dtypes=dts,
                                  shapes=not a.no_shapes, repeats=a.repeats,
                                  lean=not getattr(a, "no_lean", False),
                                  symbolic=not getattr(a, "no_symbolic", False),
                                  allow_tf32=getattr(a, "allow_tf32", False),
                                  exceedance=None if getattr(a, "strict_bound", False)
                                  else EXCEEDANCE,
                                  degeneracy=not getattr(a, "no_degeneracy", False),
                                  reference_name=os.path.basename(a.reference),
                                  candidate_name=os.path.basename(a.candidate))
            if not getattr(a, "no_process_repeat", False) and a.repeats >= 2:
                mode = "eval" if getattr(a, "eval_mode", False) else None
                got, why = process_repeat(a.reference, a.candidate, candidate, inputs, dev, mode=mode)
                if got == "differ":
                    res = VariantResult("example inputs, a second process", "repeat", SUSPECT, "TS203", why)
                    report.variants.append(res)
                    report.status = worst(report.status, SUSPECT)
                    report.add("TS203", f"nondeterministic across processes: {why}")
                elif got == "not run":
                    report.notes.append(f"two process repeat not run: {why}")
        except KernelFileError as exc:
            failure = (exc.code, str(exc))
        except Exception as exc:
            failure = ("TS021", f"{type(exc).__name__}: {exc}")
    if failure is not None:
        if agent:
            doc = error_to_agent(failure[0], failure[1], a.reference)
            doc["command"] = "kernel"
            print(dumps(doc))
        else:
            print(f"error [{failure[0]}]: {failure[1]}", file=sys.stderr)
        return 2
    doc = report_to_agent(report, a.reference, a.candidate)
    if agent:
        print(dumps(doc))
    else:
        print(report.to_text())
    if getattr(a, "json_path", None):
        with open(a.json_path, "w", encoding="utf-8") as fh:
            fh.write(dumps(doc))
    return 0 if report.status == OK else 1
