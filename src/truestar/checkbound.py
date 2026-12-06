"""The derived per element and per slice bound of `truestar check` (TS017).

The fixed floors of compare.py (relative error 1e-4 in float32, 4e-2 in bfloat16, eight times that
for the worst element or slice) are generous on purpose: one number per precision has to fit every
module. They are far above what a correct kernel errs by: a bfloat16 Linear rounds each output by
at most 2^-8 (0.4%) of its value and the bfloat16 local limit is 32%, so a kernel bug of ten times
the rounding in one row, one channel or one element passes them.

This module judges a replayed module by the bound of ``truestar.assert_derived_close`` instead
(tolerance.py): the module run in float64 on the very inputs the backend got (rounded to the model
dtype, then widened exactly), a correctly rounded run, and error model runs give each element a
standard deviation ``sigma`` of what a correct kernel can be off by. Two tests:

* element: ``|out - ref| <= lambda sigma + |rounded - ref| + 1 ulp`` (Tolerance.bound), with lambda
  the Bonferroni t quantile for the output's size (at least 8), as assert_derived_close does;
* slice: for every index of every dim (a row, a column, a channel, a batch item) of n elements, for
  every contiguous window of WINDOW elements of a 1-D output (aligned and shifted by half a window),
  and for the whole output, the rms of ``|out - ref|`` over the rms of ``max(sigma, ulp / 2)`` must be
  at most ``max(LAMBDA_RMS, lambda / sqrt(n))`` (LAMBDA_RMS = 2). The error model takes one unit
  roundoff as a rounding's standard deviation (the true one is u / sqrt(3)), so a correct slice
  sits well under its floor; a slice whose every element is several roundings off does not.

The reference here is float64 math on the rounded inputs, not the float64 model's output, so a
module that only amplifies the rounding of its inputs (TS015) is not blamed by this test.

Scope: eager torch backends that are not simulated (cpu, cuda, mps, xpu, rocm), eval mode, replayed
modules whose fixed floor verdict is OK: every leaf, and every parent with ops of its own whose
children all passed (its derivation covers its whole subtree, from its own inputs), and only when every op the module runs has an error
model (``Tolerance.unknown_ops`` empty). ``TRUESTAR_CHECK_BOUND=off`` turns the test off. A module
over the bound is SUSPECT (TS017), never DIVERGENT: divergence stays the fixed floors' call.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional

import torch

# a slice of n elements may have an rms error ratio of max(LAMBDA_RMS, element lambda / sqrt(n))
MIN_SLICE = 2
# A 1-D output has no index slices: its contiguous windows of WINDOW elements (aligned, and shifted
# by half a window, so a tile at any offset fills one) are judged as slices instead.
WINDOW = 32


def enabled() -> bool:
    """False when TRUESTAR_CHECK_BOUND is "off" (or "0"); on by default."""
    return os.environ.get("TRUESTAR_CHECK_BOUND", "on").strip().lower() not in ("off", "0", "false", "no")


def judged_on(module: torch.nn.Module, device_type: str) -> bool:
    """False for a convolution module on a backend other than the CPU: cuDNN (and MIOpen, MPS)
    pick transform algorithms (Winograd, FFT) whose error is spread over the whole output and not
    bounded by the per element sum the error model uses (measured 2026-11-30 on an RTX 5060, float16
    conv of a clean conv net: 41 of 57600 elements up to 5x over the bound, 701 ulps). The fixed
    floors still judge it."""
    conv = (torch.nn.modules.conv._ConvNd,)
    # a parent is judged over its whole subtree, so a convolution anywhere inside counts (a resnet
    # block on CUDA failed its bound through its cuDNN convolutions, 2026-12-01)
    return device_type == "cpu" or not any(isinstance(m, conv) for m in module.modules())


def _slice_worst(err: torch.Tensor, floor: torch.Tensor, use: torch.Tensor, lam: float, lam_rms: float):
    """(worst slice ratio over its limit, ratio, limit, where) over every index of every dim of size
    at least MIN_SLICE. err and floor are float64 with unused places set to zero; use is the mask."""
    best = (0.0, 0.0, 0.0, "")
    if err.ndim < 1:
        return best
    if err.ndim == 1 and err.numel() >= 2 * WINDOW:
        n = err.numel()
        for start in (0, WINDOW // 2):
            m = (n - start) // WINDOW
            if m < 1:
                continue
            sl = slice(start, start + m * WINDOW)
            e2 = (err[sl] ** 2).reshape(m, WINDOW).sum(1)
            f2 = (floor[sl] ** 2).reshape(m, WINDOW).sum(1)
            cnt = use[sl].to(torch.float64).reshape(m, WINDOW).sum(1)
            ok = cnt > 0
            ratio = torch.where(ok & (f2 > 0), (e2 / f2.clamp_min(1e-300)).sqrt(),
                                torch.where(ok & (e2 > 0), torch.full_like(e2, math.inf),
                                            torch.zeros_like(e2)))
            limit = torch.clamp(lam / cnt.clamp_min(1.0).sqrt(), min=lam_rms)
            over = ratio / limit
            j = int(over.argmax())
            v = float(over[j])
            if v > best[0]:
                a = start + j * WINDOW
                best = (v, float(ratio[j]), float(limit[j]), f"window [{a}:{a + WINDOW}] of dim 0")
        return best
    e2 = err * err
    f2 = floor * floor
    u = use.to(torch.float64)
    for k, size in enumerate(err.shape):
        if size < MIN_SLICE or err.ndim == 1:
            continue
        dims = tuple(d for d in range(err.ndim) if d != k)
        cnt = u.sum(dims)
        num = e2.sum(dims)
        den = f2.sum(dims)
        ok = cnt > 0
        ratio = torch.where(ok & (den > 0), (num / den.clamp_min(1e-300)).sqrt(),
                            torch.where(ok & (num > 0), torch.full_like(num, math.inf),
                                        torch.zeros_like(num)))
        n = cnt.clamp_min(1.0)
        limit = torch.clamp(lam / n.sqrt(), min=lam_rms)
        over = ratio / limit
        j = int(over.argmax())
        v = float(over[j])
        if v > best[0]:
            best = (v, float(ratio[j]), float(limit[j]), f"index {j} of dim {k} ({int(cnt[j])} elements)")
    return best


# Model dtypes whose bound is derived with the module's own casts kept in float64 (_derive_kept). Only
# float32: a cast KeepFloat64 keeps in a float32 model targets float32 itself, so the kept ops get
# terms at the precision they really run in. In a bfloat16 or float16 model the kept casts are to
# float32 and their ops would get terms at the half dtype's unit roundoff, 2**13 to 2**16 times too
# loose (one row 1.6% wrong passed); those models derive as written.
KEEP_DTYPES = (torch.float32,)


def _derive_kept(module, args, kwargs, outs, dtype, pol, derive):
    """derive() of the module through the model's own narrowing casts kept in float64 (KeepFloat64,
    the reference rule of truestar check, TRUESTAR_CHECK_KEEP64). The error model gives a term only
    to ops whose result is float64, so a module that casts to float32 itself (Hugging Face RMSNorm:
    x.to(torch.float32), mean, rsqrt, products, cast back) ran that whole stretch in CPU float32
    with no term at all: its bound was about the output rounding (1 ulp), and CUDA's rsqrt, a few
    ulps off by the policy's TRANSCENDENTAL_ULPS, and its own sum order of the mean came out SUSPECT
    on a correct Llama (2 to 3 ulps, every sm_120 card, 2026-12-01). Kept in float64, those ops get
    their derived terms under the model dtype's policy, which is the dtype they run in only for a
    float32 model (KEEP_DTYPES). A kept run that raises is derived again as written, as the check's
    reference is."""
    from .check import _keep64_enabled
    from .keep64 import KeepFloat64
    if _keep64_enabled() and dtype in KEEP_DTYPES:
        try:
            with KeepFloat64(dtype):
                return derive(module, args, like=outs, dtype=dtype, device="cpu", kwargs=kwargs, cache=False,
                              policy=pol)
        except Exception:  # noqa: BLE001  (as the check's kept reference run: rerun without keeping)
            pass
    return derive(module, args, like=outs, dtype=dtype, device="cpu", kwargs=kwargs, cache=False, policy=pol)


def judge(module: torch.nn.Module, args, kwargs, outs: List[torch.Tensor], dtype: torch.dtype,
          device_type: str, tf32: bool) -> Optional[Dict[str, Any]]:
    """The derived bound verdict of one replayed module, or None when it cannot be judged.

    Args:
        module: the module with the weights the backend ran (it is copied and widened to float64
            on the CPU; the module itself is not changed).
        args, kwargs: the replay inputs on the CPU, already rounded to the model dtype.
        outs: the backend's outputs of the replay, on the CPU.
        dtype: the working precision whose rounding a correct kernel makes.
        device_type: the backend's device type; its policy (reduced precision split K on CUDA)
            sets the error model.
        tf32: whether TF32 matmuls and convolutions are allowed for this module on the backend.
    Returns:
        None when the module has ops without an error model or a non float output layout, else a
        dict: ``ok``, ``worst`` ("element" or "slice"), ``ratio`` (worst error over its bound),
        ``at`` (where), ``bad_elements``, ``elements``, ``max_ulps``, ``slice_ratio``,
        ``slice_limit``, ``seconds``.
    """
    from .tolerance import (LAMBDA_RMS, _abs_floor, _ulp, derive, element_lambda, policy_for)

    # TF32: a module without a matmul or convolution never gets it; otherwise on CUDA the policy
    # reads torch's flags itself, matmul and cuDNN apart (cuDNN's TF32 is on by default and the
    # matmul one is not, so one backend wide flag would judge every float32 Linear as TF32)
    cuda = device_type == "cuda"
    pol = policy_for(dtype, "cuda" if cuda else "cpu",
                     None if (cuda and tf32 and dtype == torch.float32) else False)
    tol = _derive_kept(module, args, kwargs, outs, dtype, pol, derive)
    if tol.unknown_ops:
        return None
    if len(tol.reference) != len(outs):
        return None
    res = {"ok": True, "worst": "", "ratio": 0.0, "at": "", "bad_elements": 0, "elements": 0,
           "max_ulps": 0.0, "slice_ratio": 0.0, "slice_limit": 0.0, "seconds": tol.seconds}
    worst_over = 0.0
    for i, (o, ref) in enumerate(zip(outs, tol.reference)):
        if not (o.is_floating_point() and ref.is_floating_point()) or o.shape != ref.shape:
            if o.shape != ref.shape:
                return None
            continue
        x = o.detach().to(torch.float64)
        fin = torch.isfinite(ref) & torch.isfinite(x) & torch.isfinite(tol.rounded[i])
        if not bool(fin.any()):
            continue
        err = torch.where(fin, (x - ref).abs(), torch.zeros_like(ref))
        bnd = tol.bound(i)
        ratio = torch.where(fin, err / bnd.clamp_min(1e-300), torch.zeros_like(ref))
        n_el = int(fin.sum())
        res["elements"] += n_el
        bad = int((ratio > 1.0).sum())
        res["bad_elements"] += bad
        ulp = _ulp(ref, pol.dtype)
        res["max_ulps"] = max(res["max_ulps"], float((err / ulp).max()))
        tag = f"output {i}, " if len(outs) > 1 else ""
        flat = int(ratio.reshape(-1).argmax())
        r_el = float(ratio.reshape(-1)[flat])
        if r_el > worst_over:
            worst_over = r_el
            idx = [int(v) for v in torch.unravel_index(torch.tensor(flat), tuple(ref.shape))] if ref.ndim else []
            res.update(worst="element", ratio=r_el, at=tag + "element [" + ", ".join(map(str, idx)) + "]")
        # slice floor: the error model's standard deviation (a correct slice's rms error is about
        # sigma / sqrt(3)), at least half an ulp of the element (one rounding of its storage: equal
        # to sigma's own rounding term for an arithmetic result, and the only allowance for a copy,
        # a max or a relu, whose sigma is 0); the absolute floor keeps exact zeros apart
        floor = torch.where(fin, torch.maximum(tol.sigma[i], ulp / 2) + _abs_floor(ref, pol),
                            torch.zeros_like(ref))
        lam = element_lambda(tol.samples, n_el)
        over, sratio, slimit, where = _slice_worst(err, floor, fin, lam, LAMBDA_RMS)
        # the whole output as one slice (assert_derived_close's rms rule)
        den = float(floor[fin].pow(2).mean().sqrt())
        num = float(err[fin].pow(2).mean().sqrt())
        whole = num / den if den > 0 else (0.0 if num == 0 else math.inf)
        if whole / LAMBDA_RMS > over:
            over, sratio, slimit, where = whole / LAMBDA_RMS, whole, LAMBDA_RMS, "the whole output"
        if over > res["slice_ratio"] / max(res["slice_limit"], 1e-300) or res["slice_limit"] == 0.0:
            res["slice_ratio"], res["slice_limit"] = sratio, slimit
        if over > worst_over:
            worst_over = over
            res.update(worst="slice", ratio=over, at=tag + where)
    res["ok"] = worst_over <= 1.0
    return res


def describe(key: str, type_name: str, v: Dict[str, Any], dtype: torch.dtype) -> str:
    """One line for TS017."""
    tag = str(dtype).replace("torch.", "")
    what = ("worst element" if v["worst"] == "element" else "worst slice")
    return (f"module {key} ({type_name}): {what} at {v['at']} is {v['ratio']:.1f}x its derived {tag} bound "
            f"({v['bad_elements']} of {v['elements']} elements over their own bound, largest error "
            f"{v['max_ulps']:.0f} ulps)")
